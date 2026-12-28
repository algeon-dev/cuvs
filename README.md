# cuVS: Vector Search and Clustering on the GPU

## Algeon fork

This branch, `algeon-26.12`, is upstream cuVS `v26.12.00` plus the changes below
([diff](https://github.com/algeon-dev/cuvs/compare/v26.12.00...algeon-dev:cuvs:algeon-26.12)).
Upstream `v26.12.00` added `cuvsResourcesSetStreamPool` (NVIDIA/cuvs#2642) and fixed the
expanded L2 clamp for distinct rows with equal norms (NVIDIA/cuvs#2841), so the fork no longer
carries either.

Features (C API):

- `cuvsSelectKBatched` in `c/include/cuvs/selection/select_k.h` selects the `k` smallest or
  largest values of every row of a batch, with optional sorting. Upstream `cuvsSelectK` takes one
  row and selects the smallest only.
- `cuvsResourcesGetStreamPoolSize` and `cuvsResourcesGetStreamPoolStream` in
  `c/include/cuvs/core/c_api.h` report the size of the RAFT stream pool that
  `cuvsResourcesSetStreamPool` installs and borrow its streams, so a caller can route the device
  allocations RAFT issues on those streams.
- `cuvsGetLastErrorKind` and `cuvsErrorKind_t` classify `rmm::bad_alloc` as device and
  `std::bad_alloc` as host out-of-memory at the C API exception boundary, without parsing the
  message text.
- `cuvsIvfPqSearchWithFilter` in `c/include/cuvs/neighbors/ivf_pq.h` takes the `cuvsFilter` that
  the CAGRA and IVF-Flat searches take. Upstream `cuvsIvfPqSearch` has no filter argument.

Bug fixes:

- `cpp/cmake/patches/raft-lanczos-invariant-subspace.diff`, applied to RAFT `v26.12.00` by
  `cpp/cmake/thirdparty/get_raft.cmake`, replaces the absolute `1e-7` and `1e-6` clamps in the
  Lanczos solver with a DGKS reorthogonalization test and restarts from a random orthogonal
  vector when the Krylov space becomes invariant. Without it, spectral clustering on graphs with
  few distinct eigenvalues returns arbitrary partitions or fails to converge.
- `cuvsIvfFlatBuild`, `cuvsIvfPqBuild` and their deserialize calls hold the new index in a
  `std::unique_ptr` until the build succeeds. A build that threw, for example on device
  out-of-memory, leaked the index and the device memory it had allocated.
- `ivf::list` rethrows the allocator's `std::bad_alloc` after logging it. It raised
  `raft::logic_error`, so `cuvsGetLastErrorKind` could not report an exhausted device.
- A filtered CAGRA search returns up to `k` distinct nodes in order. The single-CTA search left
  the nodes that the filter removed as missing results in the top `k`, shifted the sorted list in
  memory order, which is not its sort order, and could return a node twice. With more than 256
  candidates per iteration, the first removed node also ended the search. The multi-kernel search
  could return a node twice, because its last sort read candidates that the list already held.
- An IVF-PQ search selects its kernel by metric. The kernel cache of a `raft::resources` ignored the
  metric, so a cosine search after an inner product search of the same shape, or the reverse,
  returned distances that were one too low.
- The device copy of a CAGRA filter payload is freed after the launch of the kernels that read it.
  A cache kept one copy for each filter address for the life of the process, 512 bytes of device
  memory outside the memory resource for almost every search. Its static destructor also freed
  them on streams that were already destroyed, so a process could crash at its exit.
- Multi-partition fused brute-force L2 sqrt searches (`L2SqrtExpanded` and `L2SqrtUnexpanded`)
  apply the square root to each partition's output slice on its CUDA stream before the merge.
  The transform previously ran on the final result buffer, so the merge read squared distances
  and returned them instead of Euclidean distances.

Build:

- KvikIO is linked statically into `libcuvs.so` with `--exclude-libs,libkvikio.a` and left out of
  the cuVS export set. The installed package then needs no KvikIO package from its consumers, and
  `libcudf.so` remains the only library that exports KvikIO symbols. Only the shared-only build
  (`CUVS_COMPILE_DYNAMIC_ONLY`) is supported this way.
- `get_raft.cmake` pins RAFT to the `v26.12.00` tag instead of the `release/26.12` branch, so the
  RAFT patch always applies to the source it was generated from.
- cuTile kernels for `sm_90` are built only with CUDA 13.3 or newer, the first `tileiras` with an
  `sm_90` target, as upstream already does for `sm_103` and `sm_107`. Below 13.3, fused 1-NN on
  `sm_90` uses the non-cuTile kernels.


## Contents

1. [Useful Resources](#useful-resources)
2. [What is cuVS?](#what-is-cuvs)
3. [Installing cuVS](#installing-cuvs)
4. [Getting Started](#getting-started)
5. [Contributing](#contributing)
6. [References](#references)

## Useful Resources

- [Documentation](https://docs.nvidia.com/cuvs): Library documentation.
- [Build and Install Guide](https://docs.nvidia.com/cuvs/installation): Instructions for installing and building cuVS.
- [Getting Started Guide](https://docs.nvidia.com/cuvs/getting-started): Guide to getting started with cuVS.
- [Code Examples](https://github.com/NVIDIA/cuvs/tree/HEAD/examples): Self-contained Code Examples.
- [API Reference Documentation](https://docs.nvidia.com/cuvs/api_reference): API Documentation.
- [GitHub repository](https://github.com/NVIDIA/cuvs): Download the cuVS source code.
- [Issue tracker](https://github.com/NVIDIA/cuvs/issues): Report issues or request features.

## What is cuVS?

cuVS contains state-of-the-art implementations of several algorithms for running approximate nearest neighbors and clustering on the GPU. It can be used directly or through the various databases and other libraries that have integrated it. The primary goal of cuVS is to simplify the use of GPUs for vector similarity search and clustering.

Vector search is an information retrieval method that has been growing in popularity over the past few  years, partly because of the rising importance of multimedia embeddings created from unstructured data and the need to perform semantic search on the embeddings to find items which are semantically similar to each other.

Vector search is also used in _data mining and machine learning_ tasks and comprises an important step in many _clustering_ and _visualization_ algorithms like [UMAP](https://arxiv.org/abs/2008.00325), [t-SNE](https://lvdmaaten.github.io/tsne/), K-means, and [HDBSCAN](https://hdbscan.readthedocs.io/en/latest/how_hdbscan_works.html).

Finally, faster vector search enables interactions between dense vectors and graphs. Converting a pile of dense vectors into nearest neighbors graphs unlocks the entire world of graph analysis algorithms, such as those found in [GraphBLAS](https://graphblas.org/) and [cuGraph](https://github.com/rapidsai/cugraph).

Below are some common use-cases for vector search


- ### Semantic search
  - Generative AI & Retrieval augmented generation (RAG)
  - Recommender systems
  - Computer vision
  - Image search
  - Text search
  - Audio search
  - Molecular search
  - Model training


- ### Data mining
  - Clustering algorithms
  - Visualization algorithms
  - Sampling algorithms
  - Class balancing
  - Ensemble methods
  - k-NN graph construction

## Why cuVS?

There are several benefits to using cuVS and GPUs for vector search, including

1. Fast index build
2. Latency critical and high throughput search
3. Parameter tuning
4. Cost savings
5. Interoperability (build on GPU, deploy on CPU)
6. Multiple language support
7. Building blocks for composing new or accelerating existing algorithms

In addition to the items above, cuVS shoulders the burden of keeping non-trivial accelerated code up to date as new NVIDIA architectures and CUDA versions are released. This provides a delightful development experience, guaranteeing that any libraries, databases, or applications built on top of it will always be getting the best performance and scale.

## cuVS Technology Stack

cuVS is built on top of the NVIDIA RAFT library of high performance machine learning primitives and provides all the necessary routines for vector search and clustering on the GPU.

![cuVS is built on top of low-level CUDA libraries and provides many important routines that enable vector search and clustering on the GPU](img/tech_stack.png "cuVS Technology Stack")



## Installing cuVS

cuVS comes with pre-built packages that can be installed through [conda](https://conda.io/projects/conda/en/latest/user-guide/getting-started.html#managing-python) and [pip](https://pip.pypa.io/en/stable/) or [tarball](https://developer.nvidia.com/cuvs-downloads). Different packages are available for the different languages supported by cuVS.

> [!NOTE]
> If compiled binary size is a concern, please note that the cuVS builds for CUDA 13 are roughly half the size of CUDA 12 builds. This is a result of improved compression rates in the newer supported CUDA drivers. We will be adopting the newer drivers for CUDA 12 builds in Spring of 2026, which will ultimately bring them down to roughly the size of the CUDA 13 builds. In the meantime, the NVIDIA cuVS team is continuing to shave down the binary sizes for all supported CUDA versions. If binary size is an issue for you, please consider linking to cuVS statically either by building from source or using pre-built `libcuvs-static` conda package.

Please see the [Build and Install Guide](https://docs.nvidia.com/cuvs/installation) for more information on installing the available cuVS packages and building from source.

### Standalone C library (Docker)

To build the standalone C library tarball (`libcuvs_c.tar.gz`) for use in your own C/C++ projects, see **[Building the standalone C library with Docker](https://docs.nvidia.com/cuvs/installation#build-the-standalone-c-library-with-docker)**.

## Getting Started

The following code snippets train an approximate nearest neighbors index for the CAGRA algorithm in the various different languages supported by cuVS.

### Python API

```python
from cuvs.neighbors import cagra

dataset = load_data()
index_params = cagra.IndexParams()

index = cagra.build(index_params, dataset)
```

### C++ API

```c++
#include <cuvs/neighbors/cagra.hpp>

using namespace cuvs::neighbors;

raft::device_matrix_view<float> dataset = load_dataset();
raft::device_resources res;

cagra::index_params index_params;

auto index = cagra::build(res, index_params, dataset);
```

For more code examples of the C++ APIs, including drop-in Cmake project templates, please refer to the [C++ examples](https://github.com/NVIDIA/cuvs/tree/HEAD/examples) directory in the codebase.

### C API

```c
#include <cuvs/neighbors/cagra.h>

cuvsResources_t res;
cuvsCagraIndexParams_t index_params;
cuvsCagraIndex_t index;

DLManagedTensor *dataset;
load_dataset(dataset);

cuvsResourcesCreate(&res);
cuvsCagraIndexParamsCreate(&index_params);
cuvsCagraIndexCreate(&index);

cuvsDataset_t dataset_view;
cuvsDatasetMakeStandardView(res, dataset, &dataset_view);

cuvsCagraBuild(res, index_params, dataset_view, index);

cuvsDatasetDestroy(dataset_view);
cuvsCagraIndexDestroy(index);
cuvsCagraIndexParamsDestroy(index_params);
cuvsResourcesDestroy(res);
```

For more code examples of the C APIs, including drop-in Cmake project templates, please refer to the [C examples](https://github.com/NVIDIA/cuvs/tree/release/26.12/examples/c)

### Rust API

```rust,no_run
use cuvs::distance::DistanceType;
use cuvs::neighbors::cagra::{Index, IndexParams, SearchParams};
use cuvs::{AsDlTensor, AsDlTensorMut, DLPackError, DLTensorView, DLTensorViewMut, Resources};

// cuVS is agnostic about where your vectors live: `build` and `search` accept
// any type implementing `AsDlTensor` (inputs) / `AsDlTensorMut` (outputs). Wrap
// your own GPU buffer by implementing these traits. See `rust/cuvs/examples`
// for a complete, runnable CUDA-backed implementation.
struct GpuTensor;
impl AsDlTensor for GpuTensor {
    fn as_dl_tensor(&self) -> Result<DLTensorView<'_>, DLPackError> {
        unimplemented!("wrap your device buffer; see rust/cuvs/examples")
    }
}
impl AsDlTensorMut for GpuTensor {
    fn as_dl_tensor_mut(&mut self) -> Result<DLTensorViewMut<'_>, DLPackError> {
        unimplemented!("wrap your device buffer; see rust/cuvs/examples")
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let res = Resources::new()?;

    // Build a CAGRA index over your dataset.
    let dataset = GpuTensor;
    let index_params = IndexParams::builder()
        .metric(DistanceType::L2Expanded)
        .graph_degree(64)
        .build()?;
    let index = Index::build(&res, &index_params, &dataset)?;

    // Search for the k nearest neighbors of each query, writing the results into
    // the neighbor and distance device buffers.
    let queries = GpuTensor;
    let (mut neighbors, mut distances) = (GpuTensor, GpuTensor);
    let search_params = SearchParams::builder().itopk_size(64).build()?;
    index.search(&res, &search_params, &queries, &mut neighbors, &mut distances)?;

    Ok(())
}
```

For more code examples of the Rust APIs, including a drop-in project templates, please refer to the [Rust examples](https://github.com/NVIDIA/cuvs/tree/release/26.12/examples/rust).

## Contributing

If you are interested in contributing to the cuVS library, please read our [Contributing guidelines](fern/pages/contributing.md). Refer to the [Developer Guide](fern/pages/developer_guide.md) for details on the developer guidelines, workflows, and principles.

## References

For the interested reader, many of the accelerated implementations in cuVS are also based on research papers which can provide a lot more background. We also ask you to please cite the corresponding algorithms by referencing them in your own research.
- [CAGRA: Highly Parallel Graph Construction and Approximate Nearest Neighbor Search](https://arxiv.org/abs/2308.15136)
- [Top-K Algorithms on GPU: A Comprehensive Study and New Methods](https://dl.acm.org/doi/10.1145/3581784.3607062)
- [Fast K-NN Graph Construction by GPU Based NN-Descent](https://dl.acm.org/doi/abs/10.1145/3459637.3482344?casa_token=O_nan1B1F5cAAAAA:QHWDEhh0wmd6UUTLY9_Gv6c3XI-5DXM9mXVaUXOYeStlpxTPmV3nKvABRfoivZAaQ3n8FWyrkWw>)
- [cuSLINK: Single-linkage Agglomerative Clustering on the GPU](https://arxiv.org/abs/2306.16354)
- [GPU Semiring Primitives for Sparse Neighborhood Methods](https://arxiv.org/abs/2104.06357)
- [VecFlow: A High-Performance Vector Data Management System for Filtered-Search on GPUs](https://arxiv.org/abs/2506.00812)
- [GPU-Native Approximate Nearest Neighbor Search with IVF-RaBitQ: Fast Index Build and Search](https://arxiv.org/abs/2602.23999)
