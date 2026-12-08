use serde_json::json;
use terrio::{
    DataType,
    multidim::{Array, ArrayInfo, Dataset, Dimension, Group},
};

fn dataset() -> Dataset {
    let mut root = Group::new("/");
    root.attributes = json!({"title":"multidimensional test","Conventions":"CF-1.8"});
    for (name, size, unlimited) in [("time", 3, true), ("y", 2, false), ("x", 4, false)] {
        root.dimensions.push(Dimension {
            name: name.into(),
            path: format!("/{name}"),
            size,
            unlimited,
            indexing_variable: Some(format!("/{name}")),
        });
    }
    for d in &root.dimensions {
        let values: Vec<i64> = (0..d.size).map(|n| n as i64).collect();
        root.arrays.push(
            Array::from_bytes(
                ArrayInfo {
                    name: d.name.clone(),
                    path: d.path.clone(),
                    data_type: DataType::I64,
                    dimensions: vec![d.clone()],
                    chunks: Some(vec![1]),
                    attributes: if d.name == "time" { json!({"units":"hours since 2000-01-01"}) } else { json!({}) },
                    coordinates: vec![d.path.clone()],
                },
                values.iter().flat_map(|n| n.to_le_bytes()).collect(),
            )
            .unwrap(),
        );
    }
    let data: Array = Array::from_bytes(
        ArrayInfo {
            name: "temperature".into(),
            path: "/temperature".into(),
            data_type: DataType::I64,
            dimensions: root.dimensions.clone(),
            chunks: Some(vec![1, 2, 2]),
            attributes: json!({"units":"K","_FillValue":-9999}),
            coordinates: root.dimensions.iter().map(|d| d.path.clone()).collect(),
        },
        (0i64..24).flat_map(i64::to_le_bytes).collect(),
    )
    .unwrap();
    root.arrays.push(data);
    let mut child = Group::new("/science");
    child.attributes = json!({"instrument":"test"});
    let mut array = root.arrays.last().unwrap().clone();
    array.info.path = "/science/temperature".into();
    child.arrays.push(array);
    root.groups.push(child);
    Dataset { driver: "Memory".into(), root }
}

#[test]
#[cfg(feature = "netcdf-hdf5")]
fn compressed_cf_packing_retains_raw_uint16_and_typed_attributes() {
    use terrio::multidim::NetcdfWriteOptions;
    let mut root = Group::new("/");
    let dim = Dimension { name: "flow".into(), path: "/flow".into(), size: 4, unlimited: false, indexing_variable: None };
    let mut packed = Array::from_bytes(
        ArrayInfo {
            name: "depth".into(),
            path: "/depth".into(),
            data_type: DataType::U16,
            dimensions: vec![dim],
            chunks: Some(vec![2]),
            attributes: json!({"_FillValue":65535}),
            coordinates: vec![],
        },
        [50u16, 100, 65534, 65535].into_iter().flat_map(u16::to_le_bytes).collect(),
    )
    .unwrap();
    packed.set_typed_attribute("scale_factor", json!(0.01f32 as f64), DataType::F32).unwrap();
    packed.set_typed_attribute("add_offset", json!(0), DataType::F32).unwrap();
    assert!(packed.set_typed_attribute("bad", json!(256), DataType::U8).is_err());
    root.arrays.push(packed);
    let ds = Dataset { driver: "Memory".into(), root };
    let bytes = ds.to_netcdf_bytes_with_options(&NetcdfWriteOptions { deflate: Some(4) }).unwrap();
    let read = terrio::multidim::open_bytes(&bytes).unwrap();
    assert_eq!(read.array("depth").unwrap().read().unwrap().bytes, ds.array("depth").unwrap().read().unwrap().bytes);
    assert_eq!(read.array("depth").unwrap().attribute_type("scale_factor"), Some(DataType::F32));
    assert!(ds.to_netcdf_bytes_with_options(&NetcdfWriteOptions { deflate: Some(10) }).is_err());
}
#[test]
fn native_typed_lazy_views_slice_index_and_transpose() {
    let ds = dataset();
    let a = ds.array("temperature").unwrap();
    let view = a.view().isel("time", 2).unwrap().slice("x", 1, 2, 2).unwrap().transpose(&[1, 0]).unwrap();
    assert_eq!(view.shape(), [2, 2]);
    assert_eq!(view.dimensions().iter().map(|d| d.name.as_str()).collect::<Vec<_>>(), ["x", "y"]);
    let b = view.read().unwrap();
    assert_eq!(b.values().unwrap(), json!([17, 21, 19, 23]));
    assert_eq!(a.view().shape(), [3, 2, 4]);
    let empty = a.view().slice("x", 4, 0, 1).unwrap().read().unwrap();
    assert!(empty.bytes.is_empty());
    assert_eq!(empty.shape, [3, 2, 0]);
    assert!(a.view().slice("x", 0, 1, 0).is_err());
    assert!(a.view().isel("time", 3).is_err());
    assert!(a.view().transpose(&[0, 0, 2]).is_err());
    assert!(ds.array("missing").is_err());
}
#[test]
fn scalar_and_large_integer_values_are_exact() {
    let a = Array::from_bytes(
        ArrayInfo {
            name: "n".into(),
            path: "/n".into(),
            data_type: DataType::U64,
            dimensions: vec![],
            chunks: None,
            attributes: json!({}),
            coordinates: vec![],
        },
        u64::MAX.to_le_bytes().to_vec(),
    )
    .unwrap();
    assert_eq!(a.read().unwrap().values().unwrap(), json!([u64::MAX]));
    assert!(a.read().unwrap().shape.is_empty());
}
#[cfg(all(feature = "netcdf-hdf5", feature = "zarr"))]
#[test]
fn netcdf_zarr_round_trip_preserves_groups_coordinates_chunks_and_unlimited_axes() {
    let dir = tempfile::tempdir().unwrap();
    let nc = dir.path().join("source.nc");
    let zarr = dir.path().join("cube.zarr");
    let back = dir.path().join("back.nc");
    let original = dataset();
    original.write(nc.to_str().unwrap()).unwrap();
    let n = terrio::multidim::open(nc.to_str().unwrap()).unwrap();
    assert_eq!(n.array("temperature").unwrap().shape(), [3, 2, 4]);
    assert_eq!(n.array("temperature").unwrap().info.chunks, Some(vec![1, 2, 2]));
    assert!(n.root.dimensions.iter().any(|d| d.name == "time" && d.unlimited));
    assert_eq!(n.array("science/temperature").unwrap().info.dimensions[0].path, "/time");
    n.write(zarr.to_str().unwrap()).unwrap();
    let z = terrio::multidim::open(zarr.to_str().unwrap()).unwrap();
    assert!(z.root.dimensions.iter().any(|d| d.name == "time" && d.unlimited));
    assert_eq!(z.array("science/temperature").unwrap().info.dimensions[0].path, "/time");
    assert_eq!(z.array("temperature").unwrap().read().unwrap().bytes, original.array("temperature").unwrap().read().unwrap().bytes);
    z.write(back.to_str().unwrap()).unwrap();
    let b = terrio::multidim::open(back.to_str().unwrap()).unwrap();
    assert_eq!(b.array("temperature").unwrap().info.chunks, Some(vec![1, 2, 2]));
    assert!(b.root.dimensions.iter().any(|d| d.name == "time" && d.unlimited));
    for a in original.root.arrays_recursive() {
        assert_eq!(b.array(&a.info.path).unwrap().read().unwrap().bytes, a.read().unwrap().bytes);
    }
    let bytes = std::fs::read(&nc).unwrap();
    let memory = terrio::multidim::open_bytes(&bytes).unwrap();
    let mut userblock = vec![0; 512];
    userblock.extend_from_slice(&bytes);
    let prefixed = terrio::multidim::open_bytes(&userblock).unwrap();
    drop(userblock);
    assert_eq!(prefixed.array("temperature").unwrap().read().unwrap().bytes, memory.array("temperature").unwrap().read().unwrap().bytes);
    drop(bytes);
    assert_eq!(
        memory.array("temperature").unwrap().view().isel("time", 1).unwrap().read().unwrap().values().unwrap(),
        json!((8..16).collect::<Vec<_>>())
    );
    assert!(original.write(nc.to_str().unwrap()).is_err());
}

#[cfg(feature = "zarr")]
#[test]
fn in_memory_store_prefixes_and_array_lifetimes() {
    let original = dataset();
    let files = original.to_zarr_store().unwrap().into_iter().map(|(name, bytes)| (format!("outer/cube.zarr/{name}"), bytes)).collect();
    let opened = terrio::multidim::open_zarr_store(files).unwrap();
    let handle = opened.array("temperature").unwrap();
    drop(opened);
    assert_eq!(handle.view().isel("time", 1).unwrap().read().unwrap().values().unwrap(), json!((8..16).collect::<Vec<_>>()));
}
#[test]
fn snapshots_reject_invalid_or_duplicate_paths() {
    let mut original = dataset();
    let first = original.root.arrays[0].clone();
    original.root.arrays.push(first);
    assert!(original.to_netcdf_bytes().unwrap_err().to_string().contains("unique"));
    let mut original = dataset();
    original.root.arrays[0].info.path = "/../escape".into();
    assert!(original.to_netcdf_bytes().is_err());
}

#[cfg(feature = "netcdf-hdf5")]
#[test]
fn netcdf_clamps_fixed_axis_chunks_and_preserves_unlimited_chunks() {
    let mut original = dataset();
    original.root.arrays[0].info.chunks = Some(vec![256]);
    original.root.arrays[1].info.chunks = Some(vec![256]);
    original.root.arrays[2].info.chunks = Some(vec![256]);
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("chunks.nc");
    original.write(file.to_str().unwrap()).unwrap();
    let opened = terrio::multidim::open(file.to_str().unwrap()).unwrap();
    assert_eq!(opened.array("time").unwrap().info.chunks, Some(vec![256]));
    assert_eq!(opened.array("y").unwrap().info.chunks, Some(vec![2]));
    assert_eq!(opened.array("x").unwrap().info.chunks, Some(vec![4]));
    for name in ["time", "y", "x"] {
        assert_eq!(opened.array(name).unwrap().read().unwrap().bytes, original.array(name).unwrap().read().unwrap().bytes);
    }
}

#[cfg(feature = "zarr")]
#[test]
fn failed_snapshot_leaves_no_destination_and_can_be_retried() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source.zarr");
    std::fs::create_dir_all(source.join("a")).unwrap();
    std::fs::write(source.join(".zgroup"), br#"{"zarr_format":2}"#).unwrap();
    std::fs::write(
        source.join("a/.zarray"),
        br#"{"zarr_format":2,"shape":[2],"chunks":[2],"dtype":"<i8","compressor":null,"fill_value":0,"order":"C","filters":null}"#,
    )
    .unwrap();
    std::fs::write(source.join("a/0"), [1]).unwrap();
    let broken = terrio::multidim::open(source.to_str().unwrap()).unwrap();
    let destination = dir.path().join("copy.zarr");
    assert!(broken.write(destination.to_str().unwrap()).is_err());
    assert!(!destination.exists());
    assert!(!std::fs::read_dir(dir.path()).unwrap().any(|e| e.unwrap().file_name().to_string_lossy().starts_with(".terrio-md-")));
    let bytes: Vec<_> = [7i64, 8].into_iter().flat_map(i64::to_le_bytes).collect();
    std::fs::write(source.join("a/0"), &bytes).unwrap();
    let fixed = terrio::multidim::open(source.to_str().unwrap()).unwrap();
    fixed.write(destination.to_str().unwrap()).unwrap();
    let copy = terrio::multidim::open(destination.to_str().unwrap()).unwrap();
    assert_eq!(copy.array("a").unwrap().read().unwrap().bytes, bytes);
    let before = std::fs::read(destination.join("a/0")).unwrap();
    assert!(fixed.write(destination.to_str().unwrap()).is_err());
    assert_eq!(std::fs::read(destination.join("a/0")).unwrap(), before);
}

#[test]
fn repeated_dimension_axes_have_positional_selections() {
    let mut ds = dataset();
    let x = ds.root.dimensions.iter().find(|d| d.name == "x").unwrap().clone();
    let a = Array::from_bytes(
        ArrayInfo {
            name: "covariance".into(),
            path: "/covariance".into(),
            data_type: DataType::I64,
            dimensions: vec![x.clone(), x],
            chunks: Some(vec![2, 2]),
            attributes: json!({}),
            coordinates: vec!["/x".into()],
        },
        (0i64..16).flat_map(i64::to_le_bytes).collect(),
    )
    .unwrap();
    assert!(a.view().isel("x", 1).is_err());
    assert_eq!(a.view().isel_axis(0, 1).unwrap().read().unwrap().values().unwrap(), json!([4, 5, 6, 7]));
    assert_eq!(a.view().slice_axis(1, 1, 2, 1).unwrap().read().unwrap().values().unwrap(), json!([1, 2, 5, 6, 9, 10, 13, 14]));
    assert!(a.view().isel_axis(2, 0).is_err());
    ds.root.arrays.push(a);
    #[cfg(feature = "zarr")]
    {
        let reopened = terrio::multidim::open_zarr_store(ds.to_zarr_store().unwrap()).unwrap();
        assert_eq!(reopened.array("covariance").unwrap().read().unwrap().values().unwrap(), json!((0..16).collect::<Vec<_>>()));
        #[cfg(feature = "netcdf-hdf5")]
        assert_eq!(
            terrio::multidim::open_bytes(&reopened.to_netcdf_bytes().unwrap()).unwrap().array("covariance").unwrap().shape(),
            [4, 4]
        );
    }
}

#[test]
fn snapshots_reject_invalid_fill_values_and_coordinate_links() {
    for fill in [json!("missing"), json!(null), json!([]), json!({})] {
        let mut ds = dataset();
        ds.root.arrays[0].info.attributes["_FillValue"] = fill;
        assert!(ds.to_netcdf_bytes().unwrap_err().to_string().contains("_FillValue"));
        #[cfg(feature = "zarr")]
        assert!(ds.to_zarr_store().unwrap_err().to_string().contains("_FillValue"));
    }
    let mut ds = dataset();
    let path = ds.root.dimensions[0].path.clone();
    fn invalid_coordinate(group: &mut Group, path: &str) {
        for d in group.dimensions.iter_mut().chain(group.arrays.iter_mut().flat_map(|a| &mut a.info.dimensions)) {
            if d.path == path {
                d.indexing_variable = Some("/x".into());
            }
        }
        for child in &mut group.groups {
            invalid_coordinate(child, path);
        }
    }
    invalid_coordinate(&mut ds.root, &path);
    assert!(ds.to_netcdf_bytes().unwrap_err().to_string().contains("indexing variable"));
}

#[cfg(feature = "zarr")]
#[test]
fn sparse_zarr_strides_skip_corrupt_intervening_chunks() {
    let files=vec![(".zgroup".into(),br#"{"zarr_format":2}"#.to_vec()),
        ("a/.zarray".into(),br#"{"zarr_format":2,"shape":[1000001],"chunks":[1],"dtype":"<u2","compressor":null,"fill_value":0,"order":"C","filters":null}"#.to_vec()),
        ("a/.zattrs".into(),br#"{"_ARRAY_DIMENSIONS":["x"]}"#.to_vec()),
        ("a/0".into(),7u16.to_le_bytes().to_vec()),("a/1000000".into(),9u16.to_le_bytes().to_vec()),("a/500000".into(),vec![1])];
    let ds = terrio::multidim::open_zarr_store(files).unwrap();
    let view = ds.array("a").unwrap().view().slice("x", 0, 2, 1000000).unwrap();
    assert_eq!(view.read().unwrap().values().unwrap(), json!([7, 9]));
}

#[cfg(feature = "zarr")]
#[test]
fn zarr_saved_dimensions_and_store_roots_are_unambiguous() {
    let files = dataset().to_zarr_store().unwrap();
    let mut stale = files.clone();
    stale.retain(|(name, _)| name != ".zmetadata");
    let attrs = stale.iter_mut().find(|(name, _)| name == ".zattrs").unwrap();
    let mut metadata: serde_json::Value = serde_json::from_slice(&attrs.1).unwrap();
    metadata["_terrio_dimensions"][0]["size"] = json!(999);
    attrs.1 = serde_json::to_vec(&metadata).unwrap();
    assert!(terrio::multidim::open_zarr_store(stale).is_err());
    let two: Vec<_> =
        files.iter().map(|(n, b)| (format!("a/{n}"), b.clone())).chain(files.iter().map(|(n, b)| (format!("bb/{n}"), b.clone()))).collect();
    assert!(terrio::multidim::open_zarr_store(two.clone()).unwrap_err().to_string().contains("multiple Zarr store roots"));
    assert!(terrio::multidim::open_zarr_store(two.into_iter().rev().collect()).is_err());
    let root = vec![(".zgroup".into(), br#"{"zarr_format":2}"#.to_vec()), ("a/.zgroup".into(), br#"{"zarr_format":2}"#.to_vec())];
    assert!(terrio::multidim::open_zarr_store(root).is_ok());
}

#[cfg(feature = "zarr")]
#[test]
fn selected_zarr_subgroups_keep_external_dimension_references() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cube.zarr");
    let original = dataset();
    original.write(path.to_str().unwrap()).unwrap();
    let expected = original.array("science/temperature").unwrap().read().unwrap().bytes;
    let group = terrio::multidim::open(&format!("ZARR:\"{}\":/science", path.display())).unwrap();
    assert_eq!(group.array("temperature").unwrap().read().unwrap().bytes, expected);
    let array = terrio::multidim::open(&format!("ZARR:\"{}\":/science/temperature", path.display())).unwrap();
    assert_eq!(array.array("array").unwrap().read().unwrap().bytes, expected);
}

#[test]
fn snapshots_are_reproducible_and_preserve_existing_destinations() {
    let ds = dataset();
    assert_eq!(ds.to_netcdf_bytes().unwrap(), ds.to_netcdf_bytes().unwrap());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("existing.nc");
    std::fs::write(&path, b"existing content").unwrap();
    assert!(ds.write(path.to_str().unwrap()).is_err());
    assert_eq!(std::fs::read(path).unwrap(), b"existing content");
}

#[cfg(all(feature = "netcdf-hdf5", feature = "zarr"))]
#[test]
fn snapshots_reject_conflicting_dimension_declarations() {
    for unlimited in [false, true] {
        let mut source = dataset();
        if unlimited {
            source.root.dimensions[0].unlimited = !source.root.dimensions[0].unlimited;
        } else {
            source.root.dimensions[0].size += 1;
        }
        assert!(source.to_netcdf_bytes().unwrap_err().to_string().contains("conflicting declarations for dimension"));
        assert!(source.to_zarr_store().unwrap_err().to_string().contains("conflicting declarations for dimension"));
    }
}

fn user_defined_fixture() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/netcdf_user_defined")
}

/// Compound, enum and vlen attributes (`tests/data/netcdf_user_defined`) as GDAL 3.13.3 reports
/// them, from the `expected.json` that `scripts/make_netcdf_user_defined_fixture.py` writes:
/// `gdalmdiminfo` prints a compound as an object of its fields (a nested enum and char as their
/// integers), a top-level enum as its integer, and a vlen or a compound with an array field as
/// `null`; `gdalinfo` keeps each key with an empty value. The enum's metadata differs (see
/// `netcdf_enum_attribute_metadata_differs_from_gdal`).
#[cfg(feature = "netcdf-hdf5")]
#[test]
fn netcdf_user_defined_attributes_match_gdal() {
    let dir = user_defined_fixture();
    let expected: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("expected.json")).unwrap()).unwrap();
    let path = dir.join("user_defined_attrs.nc");
    let path = path.to_str().unwrap();

    let ds = terrio::multidim::open(path).unwrap();
    for (group, attrs) in [("/", &ds.root.attributes), ("/z", &ds.array("/z").unwrap().info.attributes)] {
        for (name, value) in expected["multidim"][group].as_object().unwrap() {
            assert_eq!(attrs.get(name), Some(value), "{group} {name}");
        }
    }

    let raster = terrio::open_raster(path).unwrap();
    for (key, value) in expected["metadata"].as_object().unwrap() {
        if key == "z#flag" {
            continue;
        }
        let got = raster.raster.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str());
        assert_eq!(got, Some(value.as_str().unwrap()), "{key}");
    }
}

/// Known difference from GDAL 3.13.3: `gdalinfo` leaves an enum attribute empty (`z#flag=`), but
/// netcdf-reader decodes it as its base integers, so terrio's metadata reads `z#flag=1`. When
/// netcdf-reader reports enum attributes as user-defined, this test fails; expect `""` then.
#[cfg(feature = "netcdf-hdf5")]
#[test]
fn netcdf_enum_attribute_metadata_differs_from_gdal() {
    let path = user_defined_fixture().join("user_defined_attrs.nc");
    let raster = terrio::open_raster(path.to_str().unwrap()).unwrap();
    let flag = raster.raster.metadata.iter().find(|(k, _)| k == "z#flag").map(|(_, v)| v.as_str());
    assert_eq!(flag, Some("1"));
}

/// A netCDF snapshot of a file with user-defined attributes, as GDAL 3.13.3's
/// `gdalmdimtranslate -of netCDF` copies it: the attributes GDAL cannot read either (`null`, a vlen
/// or a compound with an array field) are left out, and compounds, nested ones too, are written as
/// compounds that read back as the same objects, as do copies of the copy. The types the copy
/// commits are compared with GDAL's in `multidim::netcdf`'s unit tests.
#[cfg(feature = "netcdf-hdf5")]
#[test]
fn netcdf_snapshot_of_user_defined_attributes() {
    let dir = tempfile::tempdir().unwrap();
    for (fixture, arrays) in [("user_defined_attrs.nc", &["/z"][..]), ("nested_compound_attrs.nc", &["/v0"][..])] {
        let mut previous = terrio::multidim::open(user_defined_fixture().join(fixture).to_str().unwrap()).unwrap();
        for generation in 1..=2 {
            let file = dir.path().join(format!("{generation}_{fixture}"));
            previous.write(file.to_str().unwrap()).unwrap();
            let copy = terrio::multidim::open(file.to_str().unwrap()).unwrap();
            assert_eq!(copy.root.attributes, previous.root.attributes, "{fixture} generation {generation}");
            for array in arrays {
                let expected: serde_json::Map<_, _> = previous
                    .array(array)
                    .unwrap()
                    .info
                    .attributes
                    .as_object()
                    .unwrap()
                    .iter()
                    .filter(|(_, v)| !v.is_null())
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                assert_eq!(
                    copy.array(array).unwrap().info.attributes.as_object().unwrap(),
                    &expected,
                    "{fixture} {array} generation {generation}"
                );
            }
            previous = copy;
        }
    }
    let copy = terrio::multidim::open(dir.path().join("1_user_defined_attrs.nc").to_str().unwrap()).unwrap();
    let z = &copy.array("/z").unwrap().info.attributes;
    assert_eq!(z.get("counts"), None);
    assert_eq!(z.get("grid"), None);
    assert_eq!(z.get("station"), Some(&json!({"id": 7, "elevation": 12.5})));
    assert_eq!(z.get("sample"), Some(&json!({"state": 1, "level": 200, "code": 81})));
    assert_eq!(z.get("flag"), Some(&json!(1)));
    assert_eq!(copy.root.attributes.get("origin"), Some(&json!({"id": 1, "elevation": -3.25})));
    let nested = terrio::multidim::open(dir.path().join("1_nested_compound_attrs.nc").to_str().unwrap()).unwrap();
    assert_eq!(nested.array("/v0").unwrap().info.attributes.get("site"), Some(&json!({"id": 3, "where": {"x": 1.5, "y": -2.5}})));
}

/// netCDF has no null: a `null` attribute of a source other than netCDF, such as a Zarr attribute
/// set to `null`, is left out of a netCDF snapshot rather than written as the text "null". Other
/// attributes are written as usual.
#[cfg(feature = "netcdf-hdf5")]
#[test]
fn netcdf_snapshot_leaves_out_null_attributes() {
    let mut original = dataset();
    original.root.attributes["comment"] = serde_json::Value::Null;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("nulls.nc");
    original.write(file.to_str().unwrap()).unwrap();
    let opened = terrio::multidim::open(file.to_str().unwrap()).unwrap();
    assert_eq!(opened.root.attributes.get("comment"), None);
    assert_eq!(opened.root.attributes.get("title"), Some(&json!("multidimensional test")));
}

/// Zero-length compound, enum, int, short, float and double attributes (`zero_length_attrs.h5`,
/// written with h5py) are `null` and a zero-length string attribute `[]`, as GDAL 3.13.3's
/// `gdalmdiminfo` prints them (`zero_length` in `expected.json`). A netCDF snapshot keeps the ones
/// GDAL's `gdalmdimtranslate -of netCDF` copy keeps (`zero_length_netcdf_copy`, none of them), a
/// Zarr copy keeps them as read, and a netCDF snapshot of that Zarr copy keeps the same ones.
#[cfg(feature = "netcdf-hdf5")]
#[test]
fn zero_length_attributes_are_null_and_left_out_of_snapshots() {
    let dir = user_defined_fixture();
    let expected: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("expected.json")).unwrap()).unwrap();
    let zero_length = expected["zero_length"].as_object().unwrap();
    let gdal_copy = expected["zero_length_netcdf_copy"].as_object().unwrap();
    let ds = terrio::multidim::open(dir.join("zero_length_attrs.h5").to_str().unwrap()).unwrap();
    let attrs = &ds.array("/z").unwrap().info.attributes;
    for (name, value) in zero_length {
        assert_eq!(attrs.get(name), Some(value), "{name}");
    }
    assert_eq!(attrs.get("units"), Some(&json!("m")));

    let out = tempfile::tempdir().unwrap();
    let snapshot_matches_gdal = |source: &terrio::multidim::Dataset, file: &str| {
        let file = out.path().join(file);
        source.write(file.to_str().unwrap()).unwrap();
        let opened = terrio::multidim::open(file.to_str().unwrap()).unwrap();
        let z = opened.array("/z").unwrap();
        for name in zero_length.keys() {
            assert_eq!(z.info.attributes.get(name), gdal_copy.get(name), "{name}");
        }
        assert_eq!(z.info.attributes.get("units"), Some(&json!("m")));
    };
    snapshot_matches_gdal(&ds, "copy.nc");

    #[cfg(feature = "zarr")]
    {
        let store = out.path().join("copy.zarr");
        ds.write(store.to_str().unwrap()).unwrap();
        let zarr = terrio::multidim::open(store.to_str().unwrap()).unwrap();
        let z = zarr.array("/z").unwrap();
        for (name, value) in zero_length {
            assert_eq!(z.info.attributes.get(name), Some(value), "{name}");
        }
        snapshot_matches_gdal(&zarr, "zarr_copy.nc");
    }
}

#[cfg(feature = "netcdf-hdf5")]
fn inflate_and_unshuffle(compressed: &[u8], element_size: usize) -> Vec<u8> {
    use std::io::Read as _;
    let mut decoder = flate2::read::ZlibDecoder::new(compressed);
    let mut shuffled = Vec::new();
    decoder.read_to_end(&mut shuffled).unwrap();
    if element_size <= 1 {
        return shuffled;
    }
    let n = shuffled.len() / element_size;
    let mut out = vec![0u8; shuffled.len()];
    for i in 0..n {
        for k in 0..element_size {
            out[i * element_size + k] = shuffled[k * n + i];
        }
    }
    out[n * element_size..].copy_from_slice(&shuffled[n * element_size..]);
    out
}

#[cfg(feature = "netcdf-hdf5")]
#[test]
fn streaming_packed_fim_stack_round_trips_and_verifies_byte_ranges() {
    use std::io::{Read as _, Seek as _, SeekFrom};
    use terrio::multidim::{NetcdfStreamBuilder, StreamArraySpec, StreamVariableSpec};

    let n_flow = 16usize;
    let ny = 13usize; // non-multiple of tile_y=8 -> exercises edge-tile padding
    let nx = 19usize; // non-multiple of tile_x=8 -> exercises edge-tile padding
    let tile_y = 8usize;
    let tile_x = 8usize;
    let fill_u16 = 65535u16;

    let flow: Vec<f64> = (0..n_flow).map(|i| 100.0 + i as f64 * 250.5).collect();
    let y: Vec<f64> = (0..ny).map(|i| 3_350_000.0 - i as f64 * 10.0).collect();
    let x: Vec<f64> = (0..nx).map(|i| 620_000.0 + i as f64 * 10.0).collect();
    let us_wse: Vec<f64> = (0..n_flow).map(|i| 500.25 + i as f64 * 0.75).collect();
    let ds_wse: Vec<f64> = (0..n_flow).map(|i| 495.125 + i as f64 * 0.70).collect();
    let state_kind: Vec<u8> = (0..n_flow).map(|i| (i % 3) as u8).collect();
    let gap_ft: Vec<f32> = (0..n_flow).map(|i| i as f32 * 0.125).collect();
    let layer_flags: Vec<u8> = (0..n_flow).map(|i| (i as u8) << 1).collect();

    let reach_id = 42_000_001i64;
    let to_reach_id = 42_000_002i64;
    let us_bed_ft = 492.5f64;
    let ds_bed_ft = 488.75f64;
    let head_cell_id = 9_001i64;
    let outlet_cell_id = 9_999i64;
    let spatial_ref = 0i32;

    let f64_bytes = |v: &[f64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let f32_bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();

    let mut builder = NetcdfStreamBuilder::new();
    builder
        .add_dimension("flow", n_flow)
        .unwrap()
        .add_dimension("y", ny)
        .unwrap()
        .add_dimension("x", nx)
        .unwrap()
        .set_global_attribute("Conventions", json!("CF-1.8"))
        .unwrap()
        .set_global_attribute("title", json!("FIM Gen 5.2 streaming packed depth stack"))
        .unwrap()
        .set_typed_global_attribute("schema_revision", json!(52), DataType::U16)
        .unwrap()
        .set_typed_global_attribute("nominal_dx_ft", json!(10.0), DataType::F32)
        .unwrap()
        .add_contiguous_variable(
            StreamVariableSpec::new("flow", DataType::F64, vec!["flow".into()], f64_bytes(&flow))
                .with_attribute("units", json!("ft3 s-1"))
                .unwrap()
                .with_attribute("long_name", json!("discharge"))
                .unwrap(),
        )
        .unwrap()
        .add_contiguous_variable(
            StreamVariableSpec::new("y", DataType::F64, vec!["y".into()], f64_bytes(&y))
                .with_attribute("units", json!("m"))
                .unwrap()
                .with_attribute("axis", json!("Y"))
                .unwrap(),
        )
        .unwrap()
        .add_contiguous_variable(
            StreamVariableSpec::new("x", DataType::F64, vec!["x".into()], f64_bytes(&x))
                .with_attribute("units", json!("m"))
                .unwrap()
                .with_attribute("axis", json!("X"))
                .unwrap(),
        )
        .unwrap()
        .add_contiguous_variable(StreamVariableSpec::new("us_wse", DataType::F64, vec!["flow".into()], f64_bytes(&us_wse)))
        .unwrap()
        .add_contiguous_variable(StreamVariableSpec::new("ds_wse", DataType::F64, vec!["flow".into()], f64_bytes(&ds_wse)))
        .unwrap()
        .add_contiguous_variable(StreamVariableSpec::new("state_kind", DataType::U8, vec!["flow".into()], state_kind.clone()))
        .unwrap()
        .add_contiguous_variable(StreamVariableSpec::new("gap_ft", DataType::F32, vec!["flow".into()], f32_bytes(&gap_ft)))
        .unwrap()
        .add_contiguous_variable(StreamVariableSpec::new("layer_flags", DataType::U8, vec!["flow".into()], layer_flags.clone()))
        .unwrap()
        .add_contiguous_variable(
            StreamVariableSpec::scalar("spatial_ref", DataType::I32, spatial_ref.to_le_bytes().to_vec())
                .with_attribute("crs_wkt", json!("EPSG:3857"))
                .unwrap()
                .with_attribute("GeoTransform", json!("619995.0 10.0 0.0 3350005.0 0.0 -10.0"))
                .unwrap(),
        )
        .unwrap()
        .add_contiguous_variable(StreamVariableSpec::scalar("reach_id", DataType::I64, reach_id.to_le_bytes().to_vec()))
        .unwrap()
        .add_contiguous_variable(StreamVariableSpec::scalar("to_reach_id", DataType::I64, to_reach_id.to_le_bytes().to_vec()))
        .unwrap()
        .add_contiguous_variable(StreamVariableSpec::scalar("us_bed_ft", DataType::F64, us_bed_ft.to_le_bytes().to_vec()))
        .unwrap()
        .add_contiguous_variable(StreamVariableSpec::scalar("ds_bed_ft", DataType::F64, ds_bed_ft.to_le_bytes().to_vec()))
        .unwrap()
        .add_contiguous_variable(StreamVariableSpec::scalar("head_cell_id", DataType::I64, head_cell_id.to_le_bytes().to_vec()))
        .unwrap()
        .add_contiguous_variable(StreamVariableSpec::scalar("outlet_cell_id", DataType::I64, outlet_cell_id.to_le_bytes().to_vec()))
        .unwrap()
        .add_chunked_array(
            StreamArraySpec::new("depth", DataType::U16, vec!["flow".into(), "y".into(), "x".into()], vec![1, tile_y, tile_x])
                .with_deflate(Some(4))
                .with_attribute("units", json!("ft"))
                .unwrap()
                .with_attribute("grid_mapping", json!("spatial_ref"))
                .unwrap()
                .with_typed_attribute("scale_factor", json!(0.01f32 as f64), DataType::F32)
                .unwrap()
                .with_typed_attribute("add_offset", json!(0.0), DataType::F32)
                .unwrap()
                .with_typed_attribute("_FillValue", json!(fill_u16), DataType::U16)
                .unwrap(),
        )
        .unwrap();

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reach_stack.nc");
    let mut writer = builder.create(&path).unwrap();
    assert_eq!(writer.array_shape("depth").unwrap(), &[n_flow, ny, nx]);
    assert_eq!(writer.array_chunk_shape("depth").unwrap(), &[1, tile_y, tile_x]);
    assert_eq!(writer.chunk_grid_shape("depth").unwrap(), vec![n_flow, 2, 3]);

    // Generate deterministic packed uint16 planes and stream one plane at a time.
    // 16 planes * 2 * 3 tiles = 96 chunks (> 64, exercising a multi-level HDF5 v1 B-tree!).
    let mut all_planes: Vec<Vec<u16>> = Vec::with_capacity(n_flow);
    for p in 0..n_flow {
        let mut plane = Vec::with_capacity(ny * nx);
        for r in 0..ny {
            for c in 0..nx {
                let val = if (p + r + c) % 11 == 0 { fill_u16 } else { ((p * 300 + r * 17 + c * 5) % 60_000) as u16 };
                plane.push(val);
            }
        }
        let plane_bytes: Vec<u8> = plane.iter().flat_map(|v| v.to_le_bytes()).collect();
        let written = writer.write_plane("depth", p, &plane_bytes).unwrap();
        assert_eq!(written.len(), 6);
        all_planes.push(plane);
    }
    assert_eq!(writer.written_chunk_count(), 96);
    let index = writer.finish().unwrap();
    assert_eq!(index.len(), 96);
    assert_eq!(index.file_size, std::fs::metadata(&path).unwrap().len());

    // 1. Verify via `terrio::multidim::open`.
    let opened = terrio::multidim::open(path.to_str().unwrap()).unwrap();
    assert_eq!(opened.root.attributes["Conventions"], json!("CF-1.8"));
    assert_eq!(opened.root.attribute_type("schema_revision"), Some(DataType::U16));
    assert_eq!(opened.root.attribute_type("nominal_dx_ft"), Some(DataType::F32));

    let depth = opened.array("depth").unwrap();
    assert_eq!(depth.shape(), vec![n_flow, ny, nx]);
    assert_eq!(depth.info.chunks, Some(vec![1, tile_y, tile_x]));
    assert_eq!(depth.attribute_type("scale_factor"), Some(DataType::F32));
    assert_eq!(depth.attribute_type("add_offset"), Some(DataType::F32));
    assert_eq!(depth.attribute_type("_FillValue"), Some(DataType::U16));
    assert_eq!(depth.info.attributes["_FillValue"], json!(fill_u16));
    assert_eq!(depth.info.attributes["grid_mapping"], json!("spatial_ref"));

    let expected_depth_bytes: Vec<u8> = all_planes.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(depth.read().unwrap().bytes, expected_depth_bytes);

    // Lazy hyperslab read of plane 11, rows 5..13, cols 7..19.
    let sub = depth.view().isel("flow", 11).unwrap().slice("y", 5, 8, 1).unwrap().slice("x", 7, 12, 1).unwrap().read().unwrap();
    let mut expected_sub = Vec::new();
    for r in 5..13 {
        for c in 7..19 {
            expected_sub.extend_from_slice(&all_planes[11][r * nx + c].to_le_bytes());
        }
    }
    assert_eq!(sub.bytes, expected_sub);

    // Verify all contiguous coordinate, per-layer, and scalar variables.
    assert_eq!(opened.array("flow").unwrap().read().unwrap().bytes, f64_bytes(&flow));
    assert_eq!(opened.array("y").unwrap().read().unwrap().bytes, f64_bytes(&y));
    assert_eq!(opened.array("x").unwrap().read().unwrap().bytes, f64_bytes(&x));
    assert_eq!(opened.array("us_wse").unwrap().read().unwrap().bytes, f64_bytes(&us_wse));
    assert_eq!(opened.array("ds_wse").unwrap().read().unwrap().bytes, f64_bytes(&ds_wse));
    assert_eq!(opened.array("state_kind").unwrap().read().unwrap().bytes, state_kind);
    assert_eq!(opened.array("gap_ft").unwrap().read().unwrap().bytes, f32_bytes(&gap_ft));
    assert_eq!(opened.array("layer_flags").unwrap().read().unwrap().bytes, layer_flags);
    assert_eq!(opened.array("spatial_ref").unwrap().read().unwrap().values().unwrap(), json!([spatial_ref]));
    assert_eq!(opened.array("spatial_ref").unwrap().info.attributes["crs_wkt"], json!("EPSG:3857"));
    assert_eq!(opened.array("reach_id").unwrap().read().unwrap().values().unwrap(), json!([reach_id]));
    assert_eq!(opened.array("to_reach_id").unwrap().read().unwrap().values().unwrap(), json!([to_reach_id]));
    assert_eq!(opened.array("us_bed_ft").unwrap().read().unwrap().values().unwrap(), json!([us_bed_ft]));
    assert_eq!(opened.array("ds_bed_ft").unwrap().read().unwrap().values().unwrap(), json!([ds_bed_ft]));
    assert_eq!(opened.array("head_cell_id").unwrap().read().unwrap().values().unwrap(), json!([head_cell_id]));
    assert_eq!(opened.array("outlet_cell_id").unwrap().read().unwrap().values().unwrap(), json!([outlet_cell_id]));

    // 2. Verify via `hdf5_reader` directly (dataset shapes, native values, HDF5 attribute types).
    let hdf = hdf5_reader::Hdf5File::open(&path).unwrap();
    let h5_depth = hdf.dataset("/depth").unwrap();
    assert_eq!(h5_depth.shape(), &[n_flow as u64, ny as u64, nx as u64]);
    assert_eq!(h5_depth.chunks(), Some(vec![1u32, tile_y as u32, tile_x as u32]));
    let h5_vals: Vec<u16> = h5_depth.read_array::<u16>().unwrap().iter().copied().collect();
    let expected_vals: Vec<u16> = all_planes.iter().flatten().copied().collect();
    assert_eq!(h5_vals, expected_vals);
    assert!(matches!(h5_depth.attribute("scale_factor").unwrap().datatype, hdf5_reader::Datatype::FloatingPoint { size: 4, .. }));
    assert!(matches!(h5_depth.attribute("add_offset").unwrap().datatype, hdf5_reader::Datatype::FloatingPoint { size: 4, .. }));
    assert!(matches!(h5_depth.attribute("_FillValue").unwrap().datatype, hdf5_reader::Datatype::FixedPoint { size: 2, signed: false, .. }));
    assert_eq!(hdf.dataset("/reach_id").unwrap().read_array::<i64>().unwrap().iter().copied().collect::<Vec<_>>(), vec![reach_id]);
    assert_eq!(hdf.dataset("/flow").unwrap().read_array::<f64>().unwrap().iter().copied().collect::<Vec<_>>(), flow);

    // 3. Direct physical byte-range verification: seek into the written `.nc` file at every
    //    `WrittenChunk.byte_offset` for `byte_len` bytes, inflate + unshuffle independently,
    //    and assert byte-for-byte equality with the expected padded chunk buffer.
    let mut raw_file = std::fs::File::open(&path).unwrap();
    for chunk in index.chunks_for("depth") {
        assert_eq!(chunk.array, "/depth");
        assert_eq!(chunk.filter_mask, 0);
        let [p, ty, tx] = [chunk.coords[0], chunk.coords[1], chunk.coords[2]];
        assert_eq!(chunk.element_offsets, vec![p as u64, (ty * tile_y) as u64, (tx * tile_x) as u64]);
        let mut compressed = vec![0u8; chunk.byte_len as usize];
        raw_file.seek(SeekFrom::Start(chunk.byte_offset)).unwrap();
        raw_file.read_exact(&mut compressed).unwrap();
        let decoded = inflate_and_unshuffle(&compressed, 2);
        let mut expected = Vec::with_capacity(tile_y * tile_x * 2);
        for dy in 0..tile_y {
            for dx in 0..tile_x {
                let gy = ty * tile_y + dy;
                let gx = tx * tile_x + dx;
                let sample = if gy < ny && gx < nx { all_planes[p][gy * nx + gx] } else { fill_u16 };
                expected.extend_from_slice(&sample.to_le_bytes());
            }
        }
        assert_eq!(decoded, expected, "chunk {:?} byte-range mismatch", chunk.coords);
    }
}

#[cfg(feature = "netcdf-hdf5")]
#[test]
fn streaming_multi_plane_tiled_matches_dataset_write_netcdf_exactly() {
    use std::io::{Read as _, Seek as _, SeekFrom};
    use terrio::multidim::{NetcdfStreamBuilder, NetcdfWriteOptions, StreamArraySpec, StreamVariableSpec};

    // 16 planes x 2x2 tiles ([16, 16, 20], chunks [1, 8, 10]), deflate level 4.
    let (n_flow, ny, nx) = (16usize, 16usize, 20usize);
    let (tile_y, tile_x) = (8usize, 10usize);
    let fill_u16 = 65535u16;

    let flow: Vec<f64> = (0..n_flow).map(|i| 50.0 * (i as f64 + 1.0)).collect();
    let y: Vec<f64> = (0..ny).map(|i| 1000.0 - i as f64 * 5.0).collect();
    let x: Vec<f64> = (0..nx).map(|i| 500.0 + i as f64 * 5.0).collect();
    let depth_vals: Vec<u16> = (0..(n_flow * ny * nx)).map(|i| if i % 29 == 0 { fill_u16 } else { ((i * 73) % 50_000) as u16 }).collect();
    let depth_bytes: Vec<u8> = depth_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    // Reference Dataset::write_netcdf file.
    let mut root = Group::new("/");
    root.attributes = json!({"Conventions": "CF-1.8", "source": "parity-test"});
    root.set_typed_attribute("build_id", json!(77), DataType::I32).unwrap();
    let d_flow =
        Dimension { name: "flow".into(), path: "/flow".into(), size: n_flow, unlimited: false, indexing_variable: Some("/flow".into()) };
    let d_y = Dimension { name: "y".into(), path: "/y".into(), size: ny, unlimited: false, indexing_variable: Some("/y".into()) };
    let d_x = Dimension { name: "x".into(), path: "/x".into(), size: nx, unlimited: false, indexing_variable: Some("/x".into()) };
    root.dimensions = vec![d_flow.clone(), d_y.clone(), d_x.clone()];
    for (dim, vals) in [(&d_flow, &flow), (&d_y, &y), (&d_x, &x)] {
        root.arrays.push(
            Array::from_bytes(
                ArrayInfo {
                    name: dim.name.clone(),
                    path: dim.path.clone(),
                    data_type: DataType::F64,
                    dimensions: vec![dim.clone()],
                    chunks: None,
                    attributes: json!({}),
                    coordinates: vec![dim.path.clone()],
                },
                vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
            )
            .unwrap(),
        );
    }
    let mut depth_arr = Array::from_bytes(
        ArrayInfo {
            name: "depth".into(),
            path: "/depth".into(),
            data_type: DataType::U16,
            dimensions: vec![d_flow, d_y, d_x],
            chunks: Some(vec![1, tile_y, tile_x]),
            attributes: json!({"units": "ft", "_FillValue": fill_u16}),
            coordinates: vec!["/flow".into(), "/y".into(), "/x".into()],
        },
        depth_bytes.clone(),
    )
    .unwrap();
    depth_arr.set_typed_attribute("scale_factor", json!(0.01f32 as f64), DataType::F32).unwrap();
    depth_arr.set_typed_attribute("add_offset", json!(0.0), DataType::F32).unwrap();
    root.arrays.push(depth_arr);
    let snapshot_ds = Dataset { driver: "Memory".into(), root };

    let dir = tempfile::tempdir().unwrap();
    let ref_path = dir.path().join("snapshot.nc");
    let stream_path = dir.path().join("streamed.nc");
    snapshot_ds.write_netcdf(ref_path.to_str().unwrap(), &NetcdfWriteOptions { deflate: Some(4) }).unwrap();

    // Streamed equivalent using `write_chunks` (parallel batch compression per plane).
    let mut builder = NetcdfStreamBuilder::new();
    builder
        .add_dimension("flow", n_flow)
        .unwrap()
        .add_dimension("y", ny)
        .unwrap()
        .add_dimension("x", nx)
        .unwrap()
        .set_global_attribute("Conventions", json!("CF-1.8"))
        .unwrap()
        .set_global_attribute("source", json!("parity-test"))
        .unwrap()
        .set_typed_global_attribute("build_id", json!(77), DataType::I32)
        .unwrap()
        .add_contiguous_variable(StreamVariableSpec::new(
            "flow",
            DataType::F64,
            vec!["flow".into()],
            flow.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ))
        .unwrap()
        .add_contiguous_variable(StreamVariableSpec::new(
            "y",
            DataType::F64,
            vec!["y".into()],
            y.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ))
        .unwrap()
        .add_contiguous_variable(StreamVariableSpec::new(
            "x",
            DataType::F64,
            vec!["x".into()],
            x.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ))
        .unwrap()
        .add_chunked_array(
            StreamArraySpec::new("depth", DataType::U16, vec!["flow".into(), "y".into(), "x".into()], vec![1, tile_y, tile_x])
                .with_deflate(Some(4))
                .with_attribute("units", json!("ft"))
                .unwrap()
                .with_typed_attribute("scale_factor", json!(0.01f32 as f64), DataType::F32)
                .unwrap()
                .with_typed_attribute("add_offset", json!(0.0), DataType::F32)
                .unwrap()
                .with_typed_attribute("_FillValue", json!(fill_u16), DataType::U16)
                .unwrap(),
        )
        .unwrap();

    let mut writer = builder.create(&stream_path).unwrap();
    let mut expected_chunks: Vec<([usize; 3], Vec<u8>)> = Vec::new();
    for p in 0..n_flow {
        let mut tile_coords: Vec<[usize; 3]> = Vec::new();
        let mut tile_bufs: Vec<Vec<u8>> = Vec::new();
        for ty in 0..2 {
            for tx in 0..2 {
                let mut buf = Vec::with_capacity(tile_y * tile_x * 2);
                for dy in 0..tile_y {
                    let row_start = (p * ny + ty * tile_y + dy) * nx + tx * tile_x;
                    for dx in 0..tile_x {
                        buf.extend_from_slice(&depth_vals[row_start + dx].to_le_bytes());
                    }
                }
                tile_coords.push([p, ty, tx]);
                tile_bufs.push(buf);
            }
        }
        let batch: Vec<(&[usize], &[u8])> = tile_coords.iter().zip(&tile_bufs).map(|(c, b)| (c.as_slice(), b.as_slice())).collect();
        writer.write_chunks("depth", &batch).unwrap();
        for (c, b) in tile_coords.into_iter().zip(tile_bufs) {
            expected_chunks.push((c, b));
        }
    }
    let index = writer.finish().unwrap();
    assert_eq!(index.len(), n_flow * 4);

    // Exact parity with Dataset::write_netcdf.
    let ref_opened = terrio::multidim::open(ref_path.to_str().unwrap()).unwrap();
    let stream_opened = terrio::multidim::open(stream_path.to_str().unwrap()).unwrap();
    assert_eq!(stream_opened.root.attributes, ref_opened.root.attributes);
    assert_eq!(stream_opened.root.attribute_type("build_id"), ref_opened.root.attribute_type("build_id"));
    assert_eq!(stream_opened.root.dimensions, ref_opened.root.dimensions);
    for name in ["flow", "y", "x", "depth"] {
        let a = ref_opened.array(name).unwrap();
        let b = stream_opened.array(name).unwrap();
        assert_eq!(b.info.data_type, a.info.data_type, "{name}");
        assert_eq!(b.info.dimensions, a.info.dimensions, "{name}");
        assert_eq!(b.info.chunks, a.info.chunks, "{name}");
        assert_eq!(b.info.attributes, a.info.attributes, "{name}");
        assert_eq!(b.read().unwrap().bytes, a.read().unwrap().bytes, "{name}");
    }
    for attr in ["scale_factor", "add_offset", "_FillValue"] {
        assert_eq!(
            stream_opened.array("depth").unwrap().attribute_type(attr),
            ref_opened.array("depth").unwrap().attribute_type(attr),
            "{attr}"
        );
    }

    // Independent byte-range check for all 64 tiles.
    let mut raw = std::fs::File::open(&stream_path).unwrap();
    for (chunk, (coords, expected)) in index.chunks.iter().zip(&expected_chunks) {
        assert_eq!(chunk.coords, coords);
        let mut compressed = vec![0u8; chunk.byte_len as usize];
        raw.seek(SeekFrom::Start(chunk.byte_offset)).unwrap();
        raw.read_exact(&mut compressed).unwrap();
        assert_eq!(inflate_and_unshuffle(&compressed, 2), *expected);
    }
}

#[cfg(feature = "netcdf-hdf5")]
#[test]
fn streaming_writer_supports_uncompressed_deflate0_out_of_order_sparse_interleaved_and_memory_sink() {
    use std::io::Cursor;
    use terrio::multidim::{NetcdfStreamBuilder, StreamArraySpec};

    // Uncompressed + deflate(0) + sparse + empty + tight edge chunk + out-of-order + interleaved
    // across multiple chunked arrays, streaming into an in-memory `Cursor<Vec<u8>>`.
    let mut builder = NetcdfStreamBuilder::new();
    builder
        .add_dimension("t", 3)
        .unwrap()
        .add_dimension("x", 5)
        .unwrap()
        .add_chunked_array(
            StreamArraySpec::new("raw_u16", DataType::U16, vec!["t".into(), "x".into()], vec![1, 3])
                .with_deflate(None)
                .with_typed_attribute("_FillValue", json!(65535u16), DataType::U16)
                .unwrap(),
        )
        .unwrap()
        .add_chunked_array(
            StreamArraySpec::new("z0_f32", DataType::F32, vec!["t".into(), "x".into()], vec![1, 3])
                .with_deflate(Some(0))
                .with_typed_attribute("_FillValue", json!(-9999.0), DataType::F32)
                .unwrap(),
        )
        .unwrap()
        .add_chunked_array(
            StreamArraySpec::new("empty_i16", DataType::I16, vec!["t".into(), "x".into()], vec![1, 3])
                .with_deflate(Some(1))
                .with_typed_attribute("_FillValue", json!(-7i16), DataType::I16)
                .unwrap(),
        )
        .unwrap();

    let mut writer = builder.build_writer(Cursor::new(Vec::new())).unwrap();

    // Write chunks out of order and interleaved across arrays, leaving t=1 of `raw_u16` sparse
    // (unwritten -> fills with 65535) and passing a tight 2-element edge chunk for `[0, 1]`.
    let c20_raw: Vec<u8> = [20u16, 21, 22].into_iter().flat_map(u16::to_le_bytes).collect();
    let c01_tight: Vec<u8> = [3u16, 4].into_iter().flat_map(u16::to_le_bytes).collect();
    let c00_raw: Vec<u8> = [0u16, 1, 2].into_iter().flat_map(u16::to_le_bytes).collect();
    let c21_full: Vec<u8> = [23u16, 24, 65535].into_iter().flat_map(u16::to_le_bytes).collect();

    writer.write_chunk("raw_u16", &[2, 0], &c20_raw).unwrap();
    let z0_plane0: Vec<u8> = [1.5f32, 2.5, 3.5, 4.5, 5.5].into_iter().flat_map(f32::to_le_bytes).collect();
    writer.write_plane("z0_f32", 0, &z0_plane0).unwrap();
    writer.write_chunk("raw_u16", &[0, 1], &c01_tight).unwrap();
    writer.write_chunk("raw_u16", &[0, 0], &c00_raw).unwrap();
    writer.write_chunk("raw_u16", &[2, 1], &c21_full).unwrap();

    let (cursor, index) = writer.finish_into_inner().unwrap();
    let bytes = cursor.into_inner();
    assert_eq!(index.file_size, bytes.len() as u64);
    assert_eq!(index.chunks_for("raw_u16").count(), 4);
    assert_eq!(index.chunks_for("z0_f32").count(), 2);
    assert_eq!(index.chunks_for("empty_i16").count(), 0);

    // Direct byte-range check on uncompressed chunks: raw bytes live verbatim at `[byte_offset..+byte_len]`.
    for chunk in index.chunks_for("raw_u16") {
        let slice = &bytes[chunk.byte_offset as usize..(chunk.byte_offset + chunk.byte_len) as usize];
        match chunk.coords.as_slice() {
            [0, 0] => assert_eq!(slice, c00_raw.as_slice()),
            [0, 1] => {
                let expected: Vec<u8> = [3u16, 4, 65535].into_iter().flat_map(u16::to_le_bytes).collect();
                assert_eq!(slice, expected.as_slice());
            }
            [2, 0] => assert_eq!(slice, c20_raw.as_slice()),
            [2, 1] => assert_eq!(slice, c21_full.as_slice()),
            other => panic!("unexpected chunk {other:?}"),
        }
    }
    // Direct byte-range check on deflate(0) chunks.
    for chunk in index.chunks_for("z0_f32") {
        let slice = &bytes[chunk.byte_offset as usize..(chunk.byte_offset + chunk.byte_len) as usize];
        let decoded = inflate_and_unshuffle(slice, 4);
        match chunk.coords.as_slice() {
            [0, 0] => assert_eq!(decoded, [1.5f32, 2.5, 3.5].into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>()),
            [0, 1] => assert_eq!(decoded, [4.5f32, 5.5, -9999.0].into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>()),
            other => panic!("unexpected chunk {other:?}"),
        }
    }

    // Round-trip through both `terrio::multidim::open_bytes` and `hdf5_reader`.
    let ds = terrio::multidim::open_bytes(&bytes).unwrap();
    assert_eq!(
        ds.array("raw_u16").unwrap().read().unwrap().values().unwrap(),
        json!([0, 1, 2, 3, 4, 65535, 65535, 65535, 65535, 65535, 20, 21, 22, 23, 24])
    );
    assert_eq!(
        ds.array("z0_f32").unwrap().view().isel("t", 0).unwrap().read().unwrap().values().unwrap(),
        json!([1.5, 2.5, 3.5, 4.5, 5.5])
    );
    assert_eq!(ds.array("empty_i16").unwrap().read().unwrap().values().unwrap(), json!(vec![-7; 15]));

    let hdf = hdf5_reader::Hdf5File::from_vec(bytes).unwrap();
    let h5_empty: Vec<i16> = hdf.dataset("/empty_i16").unwrap().read_array::<i16>().unwrap().iter().copied().collect();
    assert_eq!(h5_empty, vec![-7i16; 15]);
}

#[cfg(feature = "netcdf-hdf5")]
#[test]
fn streaming_writer_refuses_overwrite_cleans_up_on_drop_and_validates_inputs() {
    use terrio::multidim::{NetcdfStreamBuilder, StreamArraySpec, StreamVariableSpec};

    let dir = tempfile::tempdir().unwrap();
    let existing = dir.path().join("existing.nc");
    std::fs::write(&existing, b"keep-me").unwrap();

    let make_valid_builder = || {
        let mut b = NetcdfStreamBuilder::new();
        b.add_dimension("flow", 2)
            .unwrap()
            .add_dimension("x", 4)
            .unwrap()
            .add_chunked_array(
                StreamArraySpec::new("depth", DataType::U16, vec!["flow".into(), "x".into()], vec![1, 2]).with_deflate(Some(4)),
            )
            .unwrap();
        b
    };

    // Must refuse overwriting an existing destination file.
    assert!(make_valid_builder().create(&existing).is_err());
    assert_eq!(std::fs::read(&existing).unwrap(), b"keep-me");

    // Dropping an unfinished writer leaves no destination file and no stray temp file.
    let abandoned = dir.path().join("abandoned.nc");
    {
        let mut writer = make_valid_builder().create(&abandoned).unwrap();
        writer.write_chunk("depth", &[0, 0], &[1, 0, 2, 0]).unwrap();
        // Duplicate chunk write must be rejected.
        assert!(writer.write_chunk("depth", &[0, 0], &[1, 0, 2, 0]).is_err());
        // Out-of-bounds chunk coord must be rejected.
        assert!(writer.write_chunk("depth", &[0, 2], &[1, 0, 2, 0]).is_err());
        // Wrong byte length must be rejected.
        assert!(writer.write_chunk("depth", &[0, 1], &[1, 0]).is_err());
        // Unknown array must be rejected.
        assert!(writer.write_chunk("missing", &[0, 0], &[1, 0, 2, 0]).is_err());
    }
    assert!(!abandoned.exists());
    let entries: Vec<_> = std::fs::read_dir(dir.path()).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(entries, vec![std::ffi::OsString::from("existing.nc")]);

    // Schema validation checks.
    let mut b = NetcdfStreamBuilder::new();
    b.add_dimension("x", 4).unwrap();
    assert!(b.add_dimension("x", 4).is_err());
    assert!(b.add_chunked_array(StreamArraySpec::new("bad_lvl", DataType::U16, vec!["x".into()], vec![2]).with_deflate(Some(10))).is_err());
    assert!(b.add_chunked_array(StreamArraySpec::new("bad_dim", DataType::U16, vec!["missing".into()], vec![2])).is_err());
    assert!(b.add_chunked_array(StreamArraySpec::new("zero_chunk", DataType::U16, vec!["x".into()], vec![0])).is_err());
    assert!(b.add_contiguous_variable(StreamVariableSpec::new("bad_len", DataType::F64, vec!["x".into()], vec![0; 8])).is_err());
    assert!(
        b.add_chunked_array(
            StreamArraySpec::new("bad_fill", DataType::U8, vec!["x".into()], vec![2]).with_attribute("_FillValue", json!(999)).unwrap()
        )
        .is_err()
    );
    // Oversized attribute (> 64 KiB) is rejected before creating a file.
    let mut oversized = NetcdfStreamBuilder::new();
    oversized.add_dimension("x", 2).unwrap().set_global_attribute("huge", json!("x".repeat(70_000))).unwrap();
    assert!(oversized.create(dir.path().join("huge.nc")).is_err());
}
