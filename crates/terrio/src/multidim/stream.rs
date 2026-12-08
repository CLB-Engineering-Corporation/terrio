//! Streaming chunked NetCDF-4/HDF5 writer with physical chunk byte-range index emission.
//!
//! Unlike [`Dataset::write_netcdf`], which materializes all array payloads in memory before
//! encoding, [`StreamingNetcdfWriter`] pre-computes fixed-size HDF5 object headers at creation
//! time, streams contiguous coordinate/scalar variables up front, and writes chunked array
//! payloads directly to disk (or any `Write + Seek` sink) as chunks or planes arrive.
//! Only compact per-chunk metadata is retained in RAM so callers can stream stacks with
//! hundreds or thousands of planes within a tight memory budget and receive the exact physical
//! `(byte_offset, byte_len)` chunk index upon [`StreamingNetcdfWriter::finish`].

use super::*;
#[cfg(feature = "netcdf-hdf5")]
use std::collections::HashMap;
use std::collections::HashSet;
use std::io::{BufWriter, Seek, Write};
use std::path::{Path, PathBuf};

/// Buffer capacity for file-backed streaming writes (256 KiB).
#[cfg(feature = "netcdf-hdf5")]
const FILE_BUFFER_CAPACITY: usize = 256 * 1024;

fn normalize_path(name: &str) -> Result<String> {
    let trimmed = name.trim_matches('/');
    if trimmed.is_empty() {
        return Err(bad("variable, array, or dimension name must not be empty or '/'"));
    }
    let canonical = format!("/{trimmed}");
    if !write::valid_path(&canonical) {
        return Err(bad(format!("invalid NetCDF-4 path '{name}'")));
    }
    Ok(canonical)
}

fn leaf_name(canonical_path: &str) -> &str {
    canonical_path.rsplit('/').next().unwrap_or(canonical_path)
}

/// Physical byte-range record for one HDF5 chunk written by [`StreamingNetcdfWriter`].
///
/// The byte slice `[byte_offset .. byte_offset + byte_len]` in the written NetCDF-4/HDF5 file
/// holds the exact stored chunk payload (shuffled + DEFLATE-compressed when compression is
/// enabled on the array, or raw little-endian bytes when uncompressed).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WrittenChunk {
    /// Canonical absolute array path (for example `"/depth"`).
    pub array: String,
    /// Zero-based chunk grid coordinates along each axis (for example `[plane, tile_y, tile_x]`).
    pub coords: Vec<usize>,
    /// Element-space origin along each axis (`coords[d] * chunk_shape[d]`), matching the HDF5 B-tree key.
    pub element_offsets: Vec<u64>,
    /// Physical byte offset of the stored chunk payload from the start of the NetCDF-4/HDF5 file.
    pub byte_offset: u64,
    /// Physical byte length of the stored chunk payload in the file.
    pub byte_len: u64,
    /// HDF5 chunk filter mask (`0` indicates every filter in the pipeline was applied).
    pub filter_mask: u32,
}

/// Physical chunk byte-range index returned by [`StreamingNetcdfWriter::finish`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WrittenChunkIndex {
    /// Total finalized NetCDF-4/HDF5 file size in bytes.
    pub file_size: u64,
    /// Physical byte-range entries for every chunk written, in write order.
    pub chunks: Vec<WrittenChunk>,
}

impl WrittenChunkIndex {
    /// Number of written chunks recorded in this index.
    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    /// Whether no chunks were written.
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// Iterates over all written chunk entries belonging to `array` (`"depth"` or `"/depth"`).
    pub fn chunks_for<'a>(&'a self, array: &str) -> impl Iterator<Item = &'a WrittenChunk> {
        let canonical = format!("/{}", array.trim_matches('/'));
        self.chunks.iter().filter(move |c| c.array == canonical)
    }
}

/// Specification for a contiguous variable (coordinate, 1D/ND auxiliary array, or 0D scalar)
/// declared on a [`NetcdfStreamBuilder`].
#[derive(Debug, Clone)]
pub struct StreamVariableSpec {
    /// Variable name or absolute path (for example `"flow"`, `"spatial_ref"`, or `"/science/us_wse"`).
    pub name: String,
    /// Native numeric element type.
    pub data_type: DataType,
    /// Dimension names or paths in storage order (empty for a 0D scalar variable).
    pub dimensions: Vec<String>,
    /// Raw little-endian element bytes (length must equal `product(dim_sizes) * data_type.size_bytes()`).
    pub data: Vec<u8>,
    /// Attributes as a JSON object (strings, numbers, arrays). Non-finite floats use `"NaN"`, `"Infinity"`, `"-Infinity"`.
    pub attributes: Value,
    pub(crate) attribute_types: AttributeTypes,
}

impl StreamVariableSpec {
    /// Creates a contiguous variable specification with empty attributes.
    pub fn new(name: impl Into<String>, data_type: DataType, dimensions: Vec<String>, data: Vec<u8>) -> Self {
        Self { name: name.into(), data_type, dimensions, data, attributes: serde_json::json!({}), attribute_types: AttributeTypes::new() }
    }

    /// Creates a 0D scalar contiguous variable specification with empty attributes.
    pub fn scalar(name: impl Into<String>, data_type: DataType, data: Vec<u8>) -> Self {
        Self::new(name, data_type, Vec::new(), data)
    }

    /// Sets an attribute (string, JSON number, or array) on this variable.
    pub fn set_attribute(&mut self, name: impl Into<String>, value: Value) -> Result<()> {
        let name = name.into();
        self.attributes.as_object_mut().ok_or_else(|| bad("attributes must be a JSON object"))?.insert(name.clone(), value);
        self.attribute_types.numeric.remove(&name);
        Ok(())
    }

    /// Builder-style variant of [`Self::set_attribute`].
    pub fn with_attribute(mut self, name: impl Into<String>, value: Value) -> Result<Self> {
        self.set_attribute(name, value)?;
        Ok(self)
    }

    /// Sets a numeric scalar or vector attribute with an explicit native HDF5 type.
    pub fn set_typed_attribute(&mut self, name: impl Into<String>, value: Value, dtype: DataType) -> Result<()> {
        let name = name.into();
        write::typed_attribute(&mut self.attributes, &mut self.attribute_types, &name, value, dtype)
    }

    /// Builder-style variant of [`Self::set_typed_attribute`].
    pub fn with_typed_attribute(mut self, name: impl Into<String>, value: Value, dtype: DataType) -> Result<Self> {
        self.set_typed_attribute(name, value, dtype)?;
        Ok(self)
    }
}

/// Specification for a chunked array streamed incrementally into a [`StreamingNetcdfWriter`].
#[derive(Debug, Clone)]
pub struct StreamArraySpec {
    /// Array name or absolute path (for example `"depth"` or `"/depth"`).
    pub name: String,
    /// Native numeric element type; packed payloads are stored verbatim and never rescaled.
    pub data_type: DataType,
    /// Dimension names or paths in storage order (must have rank >= 1).
    pub dimensions: Vec<String>,
    /// Explicit chunk dimensions in elements along each axis. Fixed-size axes clamp to
    /// `dim_size.max(1)` to match [`Dataset::write_netcdf`].
    pub chunks: Vec<usize>,
    /// Optional shuffle + DEFLATE compression level `0..=9`. `None` writes uncompressed chunks.
    pub deflate: Option<u8>,
    /// Attributes as a JSON object (strings, numbers, arrays).
    pub attributes: Value,
    pub(crate) attribute_types: AttributeTypes,
}

impl StreamArraySpec {
    /// Creates a chunked array specification with uncompressed storage and empty attributes.
    pub fn new(name: impl Into<String>, data_type: DataType, dimensions: Vec<String>, chunks: Vec<usize>) -> Self {
        Self {
            name: name.into(),
            data_type,
            dimensions,
            chunks,
            deflate: None,
            attributes: serde_json::json!({}),
            attribute_types: AttributeTypes::new(),
        }
    }

    /// Sets optional shuffle + DEFLATE compression level (`0..=9`, or `None` for uncompressed).
    pub fn with_deflate(mut self, level: Option<u8>) -> Self {
        self.deflate = level;
        self
    }

    /// Sets an attribute (string, JSON number, or array) on this array.
    pub fn set_attribute(&mut self, name: impl Into<String>, value: Value) -> Result<()> {
        let name = name.into();
        self.attributes.as_object_mut().ok_or_else(|| bad("attributes must be a JSON object"))?.insert(name.clone(), value);
        self.attribute_types.numeric.remove(&name);
        Ok(())
    }

    /// Builder-style variant of [`Self::set_attribute`].
    pub fn with_attribute(mut self, name: impl Into<String>, value: Value) -> Result<Self> {
        self.set_attribute(name, value)?;
        Ok(self)
    }

    /// Sets a numeric scalar or vector attribute with an explicit native HDF5 type
    /// (for example `scale_factor` / `add_offset` as `DataType::F32` or `_FillValue` as `DataType::U16`).
    pub fn set_typed_attribute(&mut self, name: impl Into<String>, value: Value, dtype: DataType) -> Result<()> {
        let name = name.into();
        write::typed_attribute(&mut self.attributes, &mut self.attribute_types, &name, value, dtype)
    }

    /// Builder-style variant of [`Self::set_typed_attribute`].
    pub fn with_typed_attribute(mut self, name: impl Into<String>, value: Value, dtype: DataType) -> Result<Self> {
        self.set_typed_attribute(name, value, dtype)?;
        Ok(self)
    }
}

#[derive(Debug, Clone)]
struct DeclaredDimension {
    name: String,
    path: String,
    size: usize,
    unlimited: bool,
}

/// Schema builder for [`StreamingNetcdfWriter`].
///
/// Declare dimensions, global attributes, contiguous coordinate/auxiliary/scalar variables,
/// and one or more chunked arrays, then call [`Self::create`] (to write a new file without
/// overwriting an existing destination) or [`Self::build_writer`] (to stream into any
/// `Write + Seek` sink).
#[derive(Debug, Clone)]
pub struct NetcdfStreamBuilder {
    dimensions: Vec<DeclaredDimension>,
    dimension_paths: HashSet<String>,
    global_attributes: Value,
    global_attribute_types: AttributeTypes,
    contiguous_variables: Vec<StreamVariableSpec>,
    chunked_arrays: Vec<StreamArraySpec>,
    variable_paths: HashSet<String>,
}

impl Default for NetcdfStreamBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl NetcdfStreamBuilder {
    /// Creates an empty NetCDF-4 streaming schema builder.
    pub fn new() -> Self {
        Self {
            dimensions: Vec::new(),
            dimension_paths: HashSet::new(),
            global_attributes: serde_json::json!({}),
            global_attribute_types: AttributeTypes::new(),
            contiguous_variables: Vec::new(),
            chunked_arrays: Vec::new(),
            variable_paths: HashSet::new(),
        }
    }

    /// Declares a fixed-size dimension.
    pub fn add_dimension(&mut self, name: impl Into<String>, size: usize) -> Result<&mut Self> {
        self.push_dimension(name.into(), size, false)
    }

    /// Declares an unlimited dimension with initial length `size`.
    pub fn add_unlimited_dimension(&mut self, name: impl Into<String>, size: usize) -> Result<&mut Self> {
        self.push_dimension(name.into(), size, true)
    }

    fn push_dimension(&mut self, name: String, size: usize, unlimited: bool) -> Result<&mut Self> {
        let path = normalize_path(&name)?;
        if !self.dimension_paths.insert(path.clone()) {
            return Err(bad(format!("duplicate dimension '{path}'")));
        }
        let local = leaf_name(&path).to_owned();
        self.dimensions.push(DeclaredDimension { name: local, path, size, unlimited });
        Ok(self)
    }

    /// Sets a root-group global attribute (string, JSON number, or array).
    pub fn set_global_attribute(&mut self, name: impl Into<String>, value: Value) -> Result<&mut Self> {
        let name = name.into();
        self.global_attributes.as_object_mut().ok_or_else(|| bad("global attributes must be a JSON object"))?.insert(name.clone(), value);
        self.global_attribute_types.numeric.remove(&name);
        Ok(self)
    }

    /// Sets a root-group global attribute with an explicit native HDF5 numeric type.
    pub fn set_typed_global_attribute(&mut self, name: impl Into<String>, value: Value, dtype: DataType) -> Result<&mut Self> {
        let name = name.into();
        write::typed_attribute(&mut self.global_attributes, &mut self.global_attribute_types, &name, value, dtype)?;
        Ok(self)
    }

    /// Declares a contiguous variable (coordinate, 1D/ND auxiliary variable, or 0D scalar).
    ///
    /// A 1D variable whose canonical path matches a declared dimension and uses that single
    /// dimension is automatically linked as that dimension's NetCDF-4 coordinate variable
    /// (`DIMENSION_SCALE`).
    pub fn add_contiguous_variable(&mut self, mut spec: StreamVariableSpec) -> Result<&mut Self> {
        let path = normalize_path(&spec.name)?;
        if !self.variable_paths.insert(path.clone()) {
            return Err(bad(format!("duplicate variable or array '{path}'")));
        }
        if !spec.attributes.is_object() {
            return Err(bad(format!("variable '{path}' attributes must be a JSON object")));
        }
        if let Some(fill) = spec.attributes.get("_FillValue")
            && !write::valid_fill(fill, spec.data_type)
        {
            return Err(bad(format!("variable '{path}' _FillValue must be numeric and representable in {:?}", spec.data_type)));
        }
        let mut shape = Vec::with_capacity(spec.dimensions.len());
        let mut normalized_dims = Vec::with_capacity(spec.dimensions.len());
        for dim_name in &spec.dimensions {
            let dim_path = normalize_path(dim_name)?;
            let dim = self
                .dimensions
                .iter()
                .find(|d| d.path == dim_path)
                .ok_or_else(|| bad(format!("variable '{path}' references undeclared dimension '{dim_name}'")))?;
            shape.push(dim.size);
            normalized_dims.push(dim.path.clone());
        }
        let expected = elements(&shape)?.checked_mul(spec.data_type.size_bytes()).ok_or_else(|| bad("variable byte length overflows"))?;
        if spec.data.len() != expected {
            return Err(bad(format!(
                "variable '{path}' byte length {} does not match shape {shape:?} and {:?}",
                spec.data.len(),
                spec.data_type
            )));
        }
        spec.name = path;
        spec.dimensions = normalized_dims;
        self.contiguous_variables.push(spec);
        Ok(self)
    }

    /// Declares a chunked array whose chunks will be streamed incrementally.
    pub fn add_chunked_array(&mut self, mut spec: StreamArraySpec) -> Result<&mut Self> {
        let path = normalize_path(&spec.name)?;
        if !self.variable_paths.insert(path.clone()) {
            return Err(bad(format!("duplicate variable or array '{path}'")));
        }
        if !spec.attributes.is_object() {
            return Err(bad(format!("array '{path}' attributes must be a JSON object")));
        }
        if spec.deflate.is_some_and(|level| level > 9) {
            return Err(bad("deflate level must be 0..=9"));
        }
        if spec.dimensions.is_empty() {
            return Err(bad(format!("chunked array '{path}' must have at least one dimension")));
        }
        if spec.chunks.len() != spec.dimensions.len() || spec.chunks.contains(&0) {
            return Err(bad(format!("chunked array '{path}' chunk shape must have one positive size per dimension")));
        }
        if let Some(fill) = spec.attributes.get("_FillValue")
            && !write::valid_fill(fill, spec.data_type)
        {
            return Err(bad(format!("array '{path}' _FillValue must be numeric and representable in {:?}", spec.data_type)));
        }
        let mut normalized_dims = Vec::with_capacity(spec.dimensions.len());
        let mut effective_chunks = Vec::with_capacity(spec.chunks.len());
        for (dim_name, &chunk) in spec.dimensions.iter().zip(&spec.chunks) {
            let dim_path = normalize_path(dim_name)?;
            let dim = self
                .dimensions
                .iter()
                .find(|d| d.path == dim_path)
                .ok_or_else(|| bad(format!("array '{path}' references undeclared dimension '{dim_name}'")))?;
            if dim.size == 0 {
                return Err(bad(format!("chunked array '{path}' cannot use zero-length dimension '{dim_path}'")));
            }
            let clamped = if dim.unlimited { chunk } else { chunk.min(dim.size.max(1)) };
            normalized_dims.push(dim.path.clone());
            effective_chunks.push(clamped);
        }
        let chunk_bytes =
            elements(&effective_chunks)?.checked_mul(spec.data_type.size_bytes()).ok_or_else(|| bad("chunk byte length overflows"))?;
        if chunk_bytes > u32::MAX as usize {
            return Err(bad(format!("chunked array '{path}' uncompressed chunk exceeds 4 GiB HDF5 B-tree limit")));
        }
        spec.name = path;
        spec.dimensions = normalized_dims;
        spec.chunks = effective_chunks;
        self.chunked_arrays.push(spec);
        Ok(self)
    }

    /// Creates a new NetCDF-4 file at `destination` and returns a streaming writer.
    ///
    /// Refuses to overwrite an existing file (matching [`Dataset::write_netcdf`]). On native
    /// platforms the output is staged in a sibling temporary file and atomically persisted with
    /// no-clobber semantics on [`StreamingNetcdfWriter::finish`]; dropping the writer without
    /// finishing removes the temporary file without touching `destination`.
    pub fn create(self, destination: impl AsRef<Path>) -> Result<StreamingNetcdfWriter<NetcdfFileSink>> {
        let destination = destination.as_ref();
        #[cfg(feature = "netcdf-hdf5")]
        {
            // Validate schema before touching the filesystem.
            let prepared = self.prepare_hdf5()?;
            if destination.exists() {
                return Err(bad("destination already exists"));
            }
            let sink = NetcdfFileSink::create(destination)?;
            StreamingNetcdfWriter::from_prepared(sink, prepared)
        }
        #[cfg(not(feature = "netcdf-hdf5"))]
        {
            let _ = destination;
            Err(Error::disabled("netcdf-hdf5"))
        }
    }

    /// Creates a streaming NetCDF-4 writer targeting any `Write + Seek` sink
    /// (for example `std::io::Cursor<Vec<u8>>` or `std::io::BufWriter<std::fs::File>`).
    pub fn build_writer<W: Write + Seek>(self, sink: W) -> Result<StreamingNetcdfWriter<W>> {
        #[cfg(feature = "netcdf-hdf5")]
        {
            let prepared = self.prepare_hdf5()?;
            StreamingNetcdfWriter::from_prepared(sink, prepared)
        }
        #[cfg(not(feature = "netcdf-hdf5"))]
        {
            let _ = sink;
            Err(Error::disabled("netcdf-hdf5"))
        }
    }

    #[cfg(feature = "netcdf-hdf5")]
    fn prepare_hdf5(self) -> Result<PreparedStream> {
        use crate::drivers::hdf5_write::{self, Attr, H5Type, Values};
        use std::collections::BTreeMap;

        let dim_index: HashMap<&str, usize> = self.dimensions.iter().enumerate().map(|(i, d)| (d.path.as_str(), i)).collect();
        let mut committed = Vec::new();
        let mut file = hdf5_write::File {
            attrs: write::encode_attrs(&self.global_attributes, &self.global_attribute_types, &mut committed),
            ..Default::default()
        };
        file.attrs.push(Attr::text("_NCProperties", concat!("version=2,terrio=", env!("CARGO_PKG_VERSION"))));

        // Record each declared variable's (path, dimension_paths) in dataset order so we can wire
        // NetCDF-4 dimension scales identically to `write::netcdf_bytes`.
        let mut var_meta: Vec<(String, Vec<String>)> = Vec::with_capacity(self.contiguous_variables.len() + self.chunked_arrays.len());

        // 1. Contiguous variables (coordinates, 1D/ND auxiliary arrays, 0D scalars).
        for var in &self.contiguous_variables {
            let dims: Vec<&DeclaredDimension> = var.dimensions.iter().map(|p| &self.dimensions[dim_index[p.as_str()]]).collect();
            let shape: Vec<usize> = dims.iter().map(|d| d.size).collect();
            let unlimited = dims.iter().any(|d| d.unlimited);
            let mut attributes = write::encode_attrs(&var.attributes, &var.attribute_types, &mut committed);
            let fill = write::sample(&var.attributes["_FillValue"], var.data_type);
            if var.attributes.get("_FillValue").is_some() {
                attributes.retain(|a| a.name != "_FillValue");
                attributes.push(Attr {
                    name: "_FillValue".into(),
                    dtype: write::h5_dtype(var.data_type),
                    shape: None,
                    values: Values::Bytes(fill.clone()),
                });
            }
            // In HDF5, datasets with an unlimited dimension must use chunked storage.
            let chunks = unlimited.then(|| {
                write::default_chunks(&shape, var.data_type)
                    .into_iter()
                    .zip(&dims)
                    .map(|(c, d)| if d.unlimited { c as u64 } else { c.min(d.size.max(1)) as u64 })
                    .collect::<Vec<_>>()
            });
            file.datasets.push(hdf5_write::Dataset {
                name: var.name.trim_start_matches('/').into(),
                dtype: write::h5_dtype(var.data_type),
                shape: (!shape.is_empty()).then(|| shape.iter().map(|&n| n as u64).collect()),
                max_shape: unlimited.then(|| dims.iter().map(|d| if d.unlimited { u64::MAX } else { d.size as u64 }).collect()),
                data: var.data.clone(),
                fill,
                storage: hdf5_write::Storage { chunks, deflate: None },
                attrs: attributes,
            });
            var_meta.push((var.name.clone(), var.dimensions.clone()));
        }

        // 2. Streamed chunked arrays (data left empty; chunks stream directly to sink).
        let mut chunked_states = Vec::with_capacity(self.chunked_arrays.len());
        let mut chunked_lookup = HashMap::with_capacity(self.chunked_arrays.len());
        for arr in &self.chunked_arrays {
            let dims: Vec<&DeclaredDimension> = arr.dimensions.iter().map(|p| &self.dimensions[dim_index[p.as_str()]]).collect();
            let shape: Vec<usize> = dims.iter().map(|d| d.size).collect();
            let unlimited = dims.iter().any(|d| d.unlimited);
            let mut attributes = write::encode_attrs(&arr.attributes, &arr.attribute_types, &mut committed);
            let fill = write::sample(&arr.attributes["_FillValue"], arr.data_type);
            if arr.attributes.get("_FillValue").is_some() {
                attributes.retain(|a| a.name != "_FillValue");
                attributes.push(Attr {
                    name: "_FillValue".into(),
                    dtype: write::h5_dtype(arr.data_type),
                    shape: None,
                    values: Values::Bytes(fill.clone()),
                });
            }
            let dataset_index = file.datasets.len();
            file.datasets.push(hdf5_write::Dataset {
                name: arr.name.trim_start_matches('/').into(),
                dtype: write::h5_dtype(arr.data_type),
                shape: Some(shape.iter().map(|&n| n as u64).collect()),
                max_shape: unlimited.then(|| dims.iter().map(|d| if d.unlimited { u64::MAX } else { d.size as u64 }).collect()),
                data: Vec::new(),
                fill: fill.clone(),
                storage: hdf5_write::Storage {
                    deflate: arr.deflate.map(u32::from),
                    chunks: Some(arr.chunks.iter().map(|&n| n as u64).collect()),
                },
                attrs: attributes,
            });
            var_meta.push((arr.name.clone(), arr.dimensions.clone()));
            let chunk_grid: Vec<usize> = shape.iter().zip(&arr.chunks).map(|(&s, &c)| s.div_ceil(c).max(1)).collect();
            chunked_lookup.insert(arr.name.clone(), chunked_states.len());
            chunked_states.push(ChunkedArrayState {
                path: arr.name.clone(),
                dataset_index,
                data_type: arr.data_type,
                shape,
                chunk_shape: arr.chunks.clone(),
                chunk_grid,
                deflate: arr.deflate,
                fill,
                written_coords: HashSet::new(),
                btree_entries: Vec::new(),
            });
        }

        // 3. Dimension scales (matching `write::netcdf_bytes` conventions for netCDF-C & h5wasm).
        let mut scales = BTreeMap::new();
        for (id, d) in self.dimensions.iter().enumerate() {
            let existing = var_meta.iter().position(|(p, _)| p == &d.path);
            let scale = match existing {
                Some(index) => {
                    let (_, ref dims) = var_meta[index];
                    if dims.len() != 1 || dims[0] != d.path {
                        return Err(bad(format!("dimension scale '{}' conflicts with an array", d.path)));
                    }
                    index
                }
                None => {
                    let index = file.datasets.len();
                    file.datasets.push(hdf5_write::Dataset {
                        name: d.path.trim_start_matches('/').into(),
                        dtype: H5Type::Int { size: 4, signed: true },
                        shape: Some(vec![d.size as u64]),
                        max_shape: d.unlimited.then_some(vec![u64::MAX]),
                        data: vec![0; d.size.checked_mul(4).ok_or_else(|| bad("dimension scale byte length overflows"))?],
                        fill: vec![0; 4],
                        storage: hdf5_write::Storage { chunks: d.unlimited.then_some(vec![d.size.clamp(1, 256) as u64]), deflate: None },
                        attrs: vec![write::scale_text(
                            "NAME",
                            &format!("This is a netCDF dimension but not a netCDF variable. {}", d.size),
                        )],
                    });
                    index
                }
            };
            let ds = &mut file.datasets[scale];
            ds.attrs.push(write::scale_text("CLASS", "DIMENSION_SCALE"));
            if !ds.attrs.iter().any(|a| a.name == "NAME") {
                ds.attrs.push(write::scale_text("NAME", &d.name));
            }
            ds.attrs.push(write::h5_int("_Netcdf4Dimid", id as i32));
            scales.insert(d.path.clone(), scale);
        }

        for (i, (_, dims)) in var_meta.iter().enumerate() {
            if scales.values().any(|&s| s == i) {
                continue;
            }
            let indices: Vec<usize> = dims.iter().map(|dp| scales[dp]).collect();
            if !indices.is_empty() {
                file.datasets[i].attrs.push(Attr {
                    name: "DIMENSION_LIST".into(),
                    dtype: H5Type::RefVlen,
                    shape: Some(vec![indices.len() as u64]),
                    values: Values::DimensionList(indices),
                });
            }
            let ids: Vec<i32> = dims.iter().map(|dp| dim_index[dp.as_str()] as i32).collect();
            if !ids.is_empty() {
                file.datasets[i].attrs.push(Attr {
                    name: "_Netcdf4Coordinates".into(),
                    dtype: H5Type::Int { size: 4, signed: true },
                    shape: Some(vec![ids.len() as u64]),
                    values: Values::Bytes(ids.iter().flat_map(|n| n.to_le_bytes()).collect()),
                });
            }
        }

        for (dimension, &scale) in &scales {
            let references: Vec<(usize, u32)> = var_meta
                .iter()
                .enumerate()
                .filter(|(i, _)| !scales.values().any(|s| s == i))
                .flat_map(|(i, (_, dims))| {
                    dims.iter().enumerate().filter(|(_, dp)| *dp == dimension).map(move |(axis, _)| (i, axis as u32))
                })
                .collect();
            if !references.is_empty() {
                file.datasets[scale].attrs.push(Attr {
                    name: "REFERENCE_LIST".into(),
                    dtype: H5Type::RefList,
                    shape: Some(vec![references.len() as u64]),
                    values: Values::ReferenceList(references),
                });
            }
        }

        let all_attrs = file.attrs.iter().chain(file.datasets.iter().flat_map(|d| &d.attrs));
        if let Some(a) = all_attrs.into_iter().find(|a| !hdf5_write::attribute_fits(a)) {
            return Err(bad(format!("attribute {} is too large for a netCDF-4 object header (64 KiB)", a.name)));
        }

        let layout = hdf5_write::StreamLayout::prepare(file);
        Ok(PreparedStream { layout, chunked_states, chunked_lookup })
    }
}

/// File-backed sink for [`StreamingNetcdfWriter`] with atomic no-clobber persistence.
pub struct NetcdfFileSink {
    #[cfg(not(target_family = "wasm"))]
    writer: BufWriter<tempfile::NamedTempFile>,
    #[cfg(not(target_family = "wasm"))]
    destination: PathBuf,
    #[cfg(target_family = "wasm")]
    writer: BufWriter<std::fs::File>,
}

impl NetcdfFileSink {
    #[cfg(feature = "netcdf-hdf5")]
    fn create(destination: &Path) -> Result<Self> {
        #[cfg(not(target_family = "wasm"))]
        {
            let parent = destination.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
            let temporary = tempfile::NamedTempFile::new_in(parent)?;
            Ok(Self { writer: BufWriter::with_capacity(FILE_BUFFER_CAPACITY, temporary), destination: destination.to_path_buf() })
        }
        #[cfg(target_family = "wasm")]
        {
            let file = std::fs::OpenOptions::new().read(true).write(true).create_new(true).open(destination)?;
            Ok(Self { writer: BufWriter::with_capacity(FILE_BUFFER_CAPACITY, file) })
        }
    }

    #[cfg(feature = "netcdf-hdf5")]
    fn persist(self) -> Result<()> {
        #[cfg(not(target_family = "wasm"))]
        {
            let temp = self.writer.into_inner().map_err(|e| e.into_error())?;
            temp.persist_noclobber(&self.destination).map_err(|e| e.error)?;
            Ok(())
        }
        #[cfg(target_family = "wasm")]
        {
            let mut writer = self.writer;
            writer.flush()?;
            Ok(())
        }
    }
}

impl Write for NetcdfFileSink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.writer.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.writer.flush()
    }
}

impl Seek for NetcdfFileSink {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        self.writer.seek(pos)
    }
}

#[cfg(feature = "netcdf-hdf5")]
struct ChunkedArrayState {
    path: String,
    dataset_index: usize,
    data_type: DataType,
    shape: Vec<usize>,
    chunk_shape: Vec<usize>,
    chunk_grid: Vec<usize>,
    deflate: Option<u8>,
    fill: Vec<u8>,
    written_coords: HashSet<Vec<usize>>,
    btree_entries: Vec<(Vec<u64>, u32, u64)>,
}

#[cfg(feature = "netcdf-hdf5")]
struct PreparedStream {
    layout: crate::drivers::hdf5_write::StreamLayout,
    chunked_states: Vec<ChunkedArrayState>,
    chunked_lookup: HashMap<String, usize>,
}

/// Streaming NetCDF-4/HDF5 writer that writes chunks incrementally to disk or a `Write + Seek`
/// sink without retaining previous chunk payloads in memory, and emits a [`WrittenChunkIndex`]
/// upon finalization.
pub struct StreamingNetcdfWriter<W: Write + Seek = NetcdfFileSink> {
    #[cfg(feature = "netcdf-hdf5")]
    sink: W,
    #[cfg(feature = "netcdf-hdf5")]
    at: u64,
    #[cfg(feature = "netcdf-hdf5")]
    layout: crate::drivers::hdf5_write::StreamLayout,
    #[cfg(feature = "netcdf-hdf5")]
    chunked_states: Vec<ChunkedArrayState>,
    #[cfg(feature = "netcdf-hdf5")]
    chunked_lookup: HashMap<String, usize>,
    #[cfg(feature = "netcdf-hdf5")]
    written: Vec<WrittenChunk>,
    #[cfg(not(feature = "netcdf-hdf5"))]
    _marker: std::marker::PhantomData<W>,
}

impl StreamingNetcdfWriter<NetcdfFileSink> {
    /// Returns a fresh [`NetcdfStreamBuilder`].
    pub fn builder() -> NetcdfStreamBuilder {
        NetcdfStreamBuilder::new()
    }

    /// Finalizes the NetCDF-4/HDF5 file (writing chunk B-trees and finalized object headers),
    /// atomically persists it without overwriting any existing destination, and returns the
    /// exact physical chunk byte-range index.
    pub fn finish(self) -> Result<WrittenChunkIndex> {
        #[cfg(feature = "netcdf-hdf5")]
        {
            let (sink, index) = self.finish_into_inner()?;
            sink.persist()?;
            Ok(index)
        }
        #[cfg(not(feature = "netcdf-hdf5"))]
        {
            Err(Error::disabled("netcdf-hdf5"))
        }
    }
}

impl<W: Write + Seek> StreamingNetcdfWriter<W> {
    #[cfg(feature = "netcdf-hdf5")]
    fn from_prepared(mut sink: W, mut prepared: PreparedStream) -> Result<Self> {
        let at = prepared.layout.write_preamble_and_contiguous(&mut sink)?;
        Ok(Self {
            sink,
            at,
            layout: prepared.layout,
            chunked_states: prepared.chunked_states,
            chunked_lookup: prepared.chunked_lookup,
            written: Vec::new(),
        })
    }

    /// Returns the full shape of a declared chunked array.
    pub fn array_shape(&self, array: &str) -> Result<&[usize]> {
        #[cfg(feature = "netcdf-hdf5")]
        {
            let idx = self.lookup_array(array)?;
            Ok(&self.chunked_states[idx].shape)
        }
        #[cfg(not(feature = "netcdf-hdf5"))]
        {
            let _ = array;
            Err(Error::disabled("netcdf-hdf5"))
        }
    }

    /// Returns the effective HDF5 chunk shape of a declared chunked array.
    pub fn array_chunk_shape(&self, array: &str) -> Result<&[usize]> {
        #[cfg(feature = "netcdf-hdf5")]
        {
            let idx = self.lookup_array(array)?;
            Ok(&self.chunked_states[idx].chunk_shape)
        }
        #[cfg(not(feature = "netcdf-hdf5"))]
        {
            let _ = array;
            Err(Error::disabled("netcdf-hdf5"))
        }
    }

    /// Returns the number of chunks along each axis of a declared chunked array.
    pub fn chunk_grid_shape(&self, array: &str) -> Result<Vec<usize>> {
        #[cfg(feature = "netcdf-hdf5")]
        {
            let idx = self.lookup_array(array)?;
            Ok(self.chunked_states[idx].chunk_grid.clone())
        }
        #[cfg(not(feature = "netcdf-hdf5"))]
        {
            let _ = array;
            Err(Error::disabled("netcdf-hdf5"))
        }
    }

    /// Total number of chunks streamed so far across all chunked arrays.
    pub fn written_chunk_count(&self) -> usize {
        #[cfg(feature = "netcdf-hdf5")]
        {
            self.written.len()
        }
        #[cfg(not(feature = "netcdf-hdf5"))]
        {
            0
        }
    }

    /// Streams a single chunk for `array` at zero-based chunk grid coordinates `chunk_coords`.
    ///
    /// `raw_le_bytes` must be native little-endian bytes of length equal to either:
    /// - the full chunk byte size (`product(chunk_shape) * element_size`), OR
    /// - for a partial boundary (edge) chunk, the tight in-bounds region byte size
    ///   (`product(valid_dims) * element_size`), which is padded with the array's `_FillValue`
    ///   into HDF5's physical full-chunk layout.
    ///
    /// Compressed (or raw) chunk bytes are written immediately to the sink and dropped; only the
    /// compact physical byte-range record is retained.
    pub fn write_chunk(&mut self, array: &str, chunk_coords: &[usize], raw_le_bytes: &[u8]) -> Result<WrittenChunk> {
        #[cfg(feature = "netcdf-hdf5")]
        {
            let idx = self.lookup_array(array)?;
            let state = &self.chunked_states[idx];
            let kind = validate_chunk_input(state, chunk_coords, raw_le_bytes)?;
            let esize = state.data_type.size_bytes();
            let deflate = state.deflate;
            let element_offsets: Vec<u64> = chunk_coords.iter().zip(&state.chunk_shape).map(|(&c, &cs)| (c * cs) as u64).collect();

            let owned_buf: Option<Vec<u8>> = match (kind, deflate) {
                (ChunkInputKind::Full, None) => None,
                (ChunkInputKind::Full, Some(level)) => Some(crate::drivers::hdf5_write::compress(raw_le_bytes, esize, u32::from(level))),
                (ChunkInputKind::TightEdge(valid_dims), None) => {
                    Some(pad_edge_chunk(raw_le_bytes, &valid_dims, &state.chunk_shape, esize, &state.fill))
                }
                (ChunkInputKind::TightEdge(valid_dims), Some(level)) => {
                    let padded = pad_edge_chunk(raw_le_bytes, &valid_dims, &state.chunk_shape, esize, &state.fill);
                    Some(crate::drivers::hdf5_write::compress(&padded, esize, u32::from(level)))
                }
            };
            let payload = owned_buf.as_deref().unwrap_or(raw_le_bytes);
            self.append_encoded_chunk(idx, chunk_coords.to_vec(), element_offsets, payload)
        }
        #[cfg(not(feature = "netcdf-hdf5"))]
        {
            let _ = (array, chunk_coords, raw_le_bytes);
            Err(Error::disabled("netcdf-hdf5"))
        }
    }

    /// Streams a batch of chunks for `array`, compressing chunks in parallel on Terrio's
    /// fork-safe thread pool when DEFLATE compression is enabled and `chunks.len() > 1`.
    ///
    /// Chunks are written to the sink in the exact order given in `chunks`.
    pub fn write_chunks(&mut self, array: &str, chunks: &[(&[usize], &[u8])]) -> Result<Vec<WrittenChunk>> {
        #[cfg(feature = "netcdf-hdf5")]
        {
            if chunks.is_empty() {
                return Ok(Vec::new());
            }
            let idx = self.lookup_array(array)?;
            let state = &self.chunked_states[idx];
            let mut batch_seen: HashSet<&[usize]> = HashSet::with_capacity(chunks.len());
            let mut kinds = Vec::with_capacity(chunks.len());
            for &(coords, bytes) in chunks {
                if !batch_seen.insert(coords) {
                    return Err(bad(format!("duplicate chunk coordinates {coords:?} in batch for array '{}'", state.path)));
                }
                kinds.push(validate_chunk_input(state, coords, bytes)?);
            }

            if let Some(level) = state.deflate
                && chunks.len() > 1
            {
                let esize = state.data_type.size_bytes();
                let chunk_shape = state.chunk_shape.as_slice();
                let fill = state.fill.as_slice();
                let compressed: Vec<Vec<u8>> = crate::par::map_range_coarse(chunks.len(), |i| {
                    let bytes = chunks[i].1;
                    match &kinds[i] {
                        ChunkInputKind::Full => crate::drivers::hdf5_write::compress(bytes, esize, u32::from(level)),
                        ChunkInputKind::TightEdge(valid_dims) => {
                            let padded = pad_edge_chunk(bytes, valid_dims, chunk_shape, esize, fill);
                            crate::drivers::hdf5_write::compress(&padded, esize, u32::from(level))
                        }
                    }
                });
                let mut out = Vec::with_capacity(chunks.len());
                for ((coords, _), payload) in chunks.iter().zip(compressed) {
                    let element_offsets: Vec<u64> =
                        coords.iter().zip(&self.chunked_states[idx].chunk_shape).map(|(&c, &cs)| (c * cs) as u64).collect();
                    out.push(self.append_encoded_chunk(idx, coords.to_vec(), element_offsets, &payload)?);
                }
                return Ok(out);
            }

            let mut out = Vec::with_capacity(chunks.len());
            for &(coords, bytes) in chunks {
                out.push(self.write_chunk(array, coords, bytes)?);
            }
            Ok(out)
        }
        #[cfg(not(feature = "netcdf-hdf5"))]
        {
            let _ = (array, chunks);
            Err(Error::disabled("netcdf-hdf5"))
        }
    }

    /// Streams one complete plane along axis 0 (`plane_index`) for a chunked array whose rank is
    /// at least 2 and whose axis-0 chunk size is `1` (for example `[flow, y, x]` chunked as
    /// `[1, tile_y, tile_x]` or `[1, ny, nx]`).
    ///
    /// `plane_le_bytes` must contain the row-major little-endian bytes for `shape[1..]`.
    /// When the plane spans multiple tiles and DEFLATE is enabled, tiles are extracted, edge-padded
    /// with `_FillValue`, and compressed in parallel using Terrio's fork-safe thread pool before
    /// being streamed to the sink in row-major tile order.
    pub fn write_plane(&mut self, array: &str, plane_index: usize, plane_le_bytes: &[u8]) -> Result<Vec<WrittenChunk>> {
        #[cfg(feature = "netcdf-hdf5")]
        {
            let idx = self.lookup_array(array)?;
            let state = &self.chunked_states[idx];
            if state.shape.len() < 2 {
                return Err(bad(format!("write_plane requires rank >= 2, but array '{}' has rank {}", state.path, state.shape.len())));
            }
            if state.chunk_shape[0] != 1 {
                return Err(bad(format!(
                    "write_plane requires axis-0 chunk size 1, but array '{}' has chunk shape {:?}",
                    state.path, state.chunk_shape
                )));
            }
            if plane_index >= state.shape[0] {
                return Err(bad(format!(
                    "plane index {plane_index} is out of bounds for array '{}' axis 0 (size {})",
                    state.path, state.shape[0]
                )));
            }
            let esize = state.data_type.size_bytes();
            let plane_shape = &state.shape[1..];
            let expected_bytes = elements(plane_shape)?.checked_mul(esize).ok_or_else(|| bad("plane byte length overflows"))?;
            if plane_le_bytes.len() != expected_bytes {
                return Err(bad(format!(
                    "plane byte length {} does not match array '{}' plane shape {plane_shape:?} ({expected_bytes} bytes)",
                    plane_le_bytes.len(),
                    state.path
                )));
            }

            // Fast path: single chunk covers the entire plane (`[1, ny, nx]`).
            if state.chunk_shape[1..] == *plane_shape {
                let mut coords = vec![0usize; state.shape.len()];
                coords[0] = plane_index;
                let written = self.write_chunk(array, &coords, plane_le_bytes)?;
                return Ok(vec![written]);
            }

            let tile_grid = &state.chunk_grid[1..];
            let tile_count = elements(tile_grid)?;
            let mut tile_coords_list: Vec<Vec<usize>> = Vec::with_capacity(tile_count);
            for flat in 0..tile_count {
                let mut rem = flat;
                let mut coords = vec![0usize; state.shape.len()];
                coords[0] = plane_index;
                for d in (0..tile_grid.len()).rev() {
                    coords[d + 1] = rem % tile_grid[d];
                    rem /= tile_grid[d];
                }
                if state.written_coords.contains(&coords) {
                    return Err(bad(format!("chunk {coords:?} of array '{}' has already been written", state.path)));
                }
                tile_coords_list.push(coords);
            }

            let tile_shape = &state.chunk_shape[1..];
            let fill = &state.fill;
            if let Some(level) = state.deflate
                && tile_count > 1
            {
                let compressed: Vec<Vec<u8>> = crate::par::map_range_coarse(tile_count, |t| {
                    let tile_buf = extract_plane_tile(plane_le_bytes, plane_shape, tile_shape, &tile_coords_list[t][1..], esize, fill);
                    crate::drivers::hdf5_write::compress(&tile_buf, esize, u32::from(level))
                });
                let mut out = Vec::with_capacity(tile_count);
                for (coords, payload) in tile_coords_list.into_iter().zip(compressed) {
                    let element_offsets: Vec<u64> =
                        coords.iter().zip(&self.chunked_states[idx].chunk_shape).map(|(&c, &cs)| (c * cs) as u64).collect();
                    out.push(self.append_encoded_chunk(idx, coords, element_offsets, &payload)?);
                }
                return Ok(out);
            }

            let deflate = state.deflate;
            let plane_shape_owned = plane_shape.to_vec();
            let tile_shape_owned = tile_shape.to_vec();
            let fill_owned = fill.clone();
            let mut out = Vec::with_capacity(tile_count);
            for coords in tile_coords_list {
                let tile_buf = extract_plane_tile(plane_le_bytes, &plane_shape_owned, &tile_shape_owned, &coords[1..], esize, &fill_owned);
                let payload = match deflate {
                    Some(level) => crate::drivers::hdf5_write::compress(&tile_buf, esize, u32::from(level)),
                    None => tile_buf,
                };
                let element_offsets: Vec<u64> =
                    coords.iter().zip(&self.chunked_states[idx].chunk_shape).map(|(&c, &cs)| (c * cs) as u64).collect();
                out.push(self.append_encoded_chunk(idx, coords, element_offsets, &payload)?);
            }
            Ok(out)
        }
        #[cfg(not(feature = "netcdf-hdf5"))]
        {
            let _ = (array, plane_index, plane_le_bytes);
            Err(Error::disabled("netcdf-hdf5"))
        }
    }

    /// Finalizes the NetCDF-4/HDF5 stream into the underlying `Write + Seek` sink and returns
    /// `(sink, WrittenChunkIndex)`.
    pub fn finish_into_inner(self) -> Result<(W, WrittenChunkIndex)> {
        #[cfg(feature = "netcdf-hdf5")]
        {
            let mut this = self;
            let chunk_tables: Vec<_> = this.chunked_states.into_iter().map(|s| (s.dataset_index, s.btree_entries)).collect();
            let eof = this.layout.finish(&mut this.sink, this.at, chunk_tables)?;
            Ok((this.sink, WrittenChunkIndex { file_size: eof, chunks: this.written }))
        }
        #[cfg(not(feature = "netcdf-hdf5"))]
        {
            Err(Error::disabled("netcdf-hdf5"))
        }
    }

    #[cfg(feature = "netcdf-hdf5")]
    fn lookup_array(&self, array: &str) -> Result<usize> {
        let canonical = normalize_path(array)?;
        self.chunked_lookup.get(&canonical).copied().ok_or_else(|| bad(format!("no chunked array named '{array}'")))
    }

    #[cfg(feature = "netcdf-hdf5")]
    fn append_encoded_chunk(&mut self, idx: usize, coords: Vec<usize>, element_offsets: Vec<u64>, payload: &[u8]) -> Result<WrittenChunk> {
        let byte_len_u32 =
            u32::try_from(payload.len()).map_err(|_| bad(format!("encoded chunk {coords:?} exceeds 4 GiB HDF5 B-tree size limit")))?;
        let byte_len = u64::from(byte_len_u32);
        let byte_offset = self.at;
        let next_at = self.at.checked_add(byte_len).ok_or_else(|| bad("NetCDF-4 file offset overflows u64"))?;

        self.sink.write_all(payload)?;
        self.at = next_at;

        let state = &mut self.chunked_states[idx];
        state.written_coords.insert(coords.clone());
        state.btree_entries.push((element_offsets.clone(), byte_len_u32, byte_offset));

        let record = WrittenChunk { array: state.path.clone(), coords, element_offsets, byte_offset, byte_len, filter_mask: 0 };
        self.written.push(record.clone());
        Ok(record)
    }
}

#[cfg(feature = "netcdf-hdf5")]
enum ChunkInputKind {
    Full,
    TightEdge(Vec<usize>),
}

#[cfg(feature = "netcdf-hdf5")]
fn validate_chunk_input(state: &ChunkedArrayState, chunk_coords: &[usize], raw_le_bytes: &[u8]) -> Result<ChunkInputKind> {
    let rank = state.shape.len();
    if chunk_coords.len() != rank {
        return Err(bad(format!(
            "chunk coordinates {chunk_coords:?} have rank {}, expected {rank} for array '{}'",
            chunk_coords.len(),
            state.path
        )));
    }
    let mut valid_dims = Vec::with_capacity(rank);
    let mut is_edge = false;
    for (d, &coord) in chunk_coords.iter().enumerate() {
        if coord >= state.chunk_grid[d] {
            return Err(bad(format!(
                "chunk coordinate {coord} along axis {d} is out of bounds for array '{}' (grid size {})",
                state.path, state.chunk_grid[d]
            )));
        }
        let origin = coord * state.chunk_shape[d];
        let valid = (state.shape[d] - origin).min(state.chunk_shape[d]);
        is_edge |= valid < state.chunk_shape[d];
        valid_dims.push(valid);
    }
    if state.written_coords.contains(chunk_coords) {
        return Err(bad(format!("chunk {chunk_coords:?} of array '{}' has already been written", state.path)));
    }
    let esize = state.data_type.size_bytes();
    let full_bytes = elements(&state.chunk_shape)?.checked_mul(esize).ok_or_else(|| bad("chunk byte length overflows"))?;
    if raw_le_bytes.len() == full_bytes {
        return Ok(ChunkInputKind::Full);
    }
    if is_edge {
        let valid_bytes = elements(&valid_dims)?.checked_mul(esize).ok_or_else(|| bad("chunk byte length overflows"))?;
        if raw_le_bytes.len() == valid_bytes {
            return Ok(ChunkInputKind::TightEdge(valid_dims));
        }
        return Err(bad(format!(
            "edge chunk {chunk_coords:?} of array '{}' expects {full_bytes} (full) or {valid_bytes} (tight edge) bytes, got {}",
            state.path,
            raw_le_bytes.len()
        )));
    }
    Err(bad(format!("chunk {chunk_coords:?} of array '{}' expects {full_bytes} bytes, got {}", state.path, raw_le_bytes.len())))
}

/// Copies a tight row-major edge chunk (`valid_dims`) into a full-sized HDF5 chunk buffer
/// (`chunk_shape`), filling out-of-bounds lanes with `fill`.
#[cfg(feature = "netcdf-hdf5")]
fn pad_edge_chunk(src: &[u8], valid_dims: &[usize], chunk_shape: &[usize], esize: usize, fill: &[u8]) -> Vec<u8> {
    let rank = chunk_shape.len();
    let total_elems: usize = chunk_shape.iter().product();
    let mut dst = fill.repeat(total_elems);
    let inner_valid = valid_dims[rank - 1];
    let inner_chunk = chunk_shape[rank - 1];
    let outer_rows: usize = valid_dims[..rank - 1].iter().product();
    let mut chunk_row_strides = vec![1usize; rank - 1];
    for d in (0..rank - 1).rev() {
        if d + 1 < rank - 1 {
            chunk_row_strides[d] = chunk_row_strides[d + 1] * chunk_shape[d + 1];
        }
    }
    let copy_bytes = inner_valid * esize;
    for row_idx in 0..outer_rows {
        let mut rem = row_idx;
        let mut dst_row = 0usize;
        for d in (0..rank - 1).rev() {
            let coord = rem % valid_dims[d];
            rem /= valid_dims[d];
            dst_row += coord * chunk_row_strides[d];
        }
        let src_off = row_idx * copy_bytes;
        let dst_off = dst_row * inner_chunk * esize;
        dst[dst_off..dst_off + copy_bytes].copy_from_slice(&src[src_off..src_off + copy_bytes]);
    }
    dst
}

/// Extracts one row-major tile from a plane (`plane_shape`, rank >= 1) into a full-sized
/// chunk buffer (`tile_shape`), padding boundary lanes with `fill`.
#[cfg(feature = "netcdf-hdf5")]
fn extract_plane_tile(
    plane: &[u8],
    plane_shape: &[usize],
    tile_shape: &[usize],
    tile_coords: &[usize],
    esize: usize,
    fill: &[u8],
) -> Vec<u8> {
    let pr = plane_shape.len();
    let origins: Vec<usize> = tile_coords.iter().zip(tile_shape).map(|(&c, &ts)| c * ts).collect();
    let valid: Vec<usize> = (0..pr).map(|d| (plane_shape[d] - origins[d]).min(tile_shape[d])).collect();
    let tile_elems: usize = tile_shape.iter().product();
    let is_full = valid == tile_shape;
    let mut dst = if is_full { vec![0u8; tile_elems * esize] } else { fill.repeat(tile_elems) };

    let inner_valid = valid[pr - 1];
    let inner_tile = tile_shape[pr - 1];
    let copy_bytes = inner_valid * esize;
    let outer_rows: usize = valid[..pr - 1].iter().product();

    let mut plane_strides = vec![1usize; pr];
    for d in (0..pr - 1).rev() {
        plane_strides[d] = plane_strides[d + 1] * plane_shape[d + 1];
    }
    let mut tile_row_strides = vec![1usize; pr - 1];
    for d in (0..pr - 1).rev() {
        if d + 1 < pr - 1 {
            tile_row_strides[d] = tile_row_strides[d + 1] * tile_shape[d + 1];
        }
    }

    for row_idx in 0..outer_rows {
        let mut rem = row_idx;
        let mut dst_row = 0usize;
        let mut src_elem = origins[pr - 1];
        for d in (0..pr - 1).rev() {
            let local = rem % valid[d];
            rem /= valid[d];
            dst_row += local * tile_row_strides[d];
            src_elem += (origins[d] + local) * plane_strides[d];
        }
        let src_off = src_elem * esize;
        let dst_off = dst_row * inner_tile * esize;
        dst[dst_off..dst_off + copy_bytes].copy_from_slice(&plane[src_off..src_off + copy_bytes]);
    }
    dst
}
