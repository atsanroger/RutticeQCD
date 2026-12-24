# bridge_cuda: High-Performance GPU Lattice QCD Library

`bridge_cuda` is a modernized, standalone CUDA/C++ kernel library for Lattice QCD, originally refactored and extracted from the Bridge++ CUDA codebase (`test_alt_amg_dw_GEMM`, Wei-Lun Chen, Issaku Kanamori, Hideo Matsufuru).

It holds GPU kernels for Wilson, Clover, and Möbius Domain Wall Fermions (MDWF), Domain Decomposition (SAP / Block DD), Adaptive Multigrid (AMG), Multi-RHS Dirac operators, gauge actions & smearing, and linear algebra routines. Section 2 says which of them are checked against the CPU operators of RutticeQCD; the others are not.

---

## 1. Architectural Layout (RutticeQCD Hierarchy)

The directory structure and namespace strictly mirror the modular architecture of RutticeQCD:

```
cuda_bridge/
├── CMakeLists.txt
├── README.md
├── HISTORY.md                    # Changes of the device code and the measurements behind them
├── LICENSE
├── include/
│   ├── bridge_cuda.h             # The C interface Rust binds (every entry commented)
│   ├── base/
│   │   ├── alloc.cuh             # Allocations that give back what the memory pool keeps if refused; the current device
│   │   ├── constant.h            # NColor, NDim, the warp size
│   │   ├── types.h               # Geometry, CommInfo (several processes), parameter structs
│   │   ├── field_layout.cuh      # Blocks of 32 sites; GridStride
│   │   ├── su3.cuh               # SU(3) products and the third row from the first two
│   │   └── gamma.cuh             # gamma matrices, chiral projections
│   ├── fermion/
│   │   ├── hops.cuh              # The hops of all three operators (Wilson and clover D too), parts for several processes
│   │   ├── clover.cuh            # T psi, the block of the clover operator within a site
│   │   ├── clover_links.cuh      # The clover term and its force made of the links
│   │   ├── launch.cuh            # What the fermion launchers share on the host: volume, comm_info_of
│   │   ├── mdwf.cuh              # Möbius DWF: D in one pass, the fifth dimension
│   │   ├── fifth_gemm.cuh        # What acts within a site of the DWF operator, as a matrix product (mma)
│   │   └── force.cuh             # The derivative of the hops by the links
│   ├── gauge/
│   │   ├── link_matrix.cuh       # 3 x 3 matrices of the paths of links, the extended lattice
│   │   ├── stout.cuh             # Stout smearing and its chain rule
│   │   ├── links.cuh             # HMC's operations on the links, the gauge force and action
│   │   └── from_bridge.cuh       # The links of a Bridge++ field in the layout of the kernels
│   ├── multigrid/
│   │   ├── interpolation.cuh     # P (folded in s, or in spin for Ls = 1), restriction and prolongation
│   │   ├── coarse_op.cuh         # The coarse operator: applied, assembled, its adjoint, the neighbor copies
│   │   ├── block_linalg.cuh      # The inverses of the dense matrices of the coarse sites
│   │   ├── levels.cuh            # The levels below the coarse lattice
│   │   └── sap.cuh               # The Schwarz smoother: block minimal-residual steps
│   └── linalg/
│       ├── blas.cuh              # The linear algebra of sets of vectors, deterministic reductions
│       └── cast.cuh              # f64 <-> f32
├── src/                          # The launchers, extern "C", one per precision
│   ├── fermion/                  # clover.cu, clover_links.cu, force.cu, hops.cu (the hops of all three operators), mdwf.cu, fifth_gemm.cu
│   ├── gauge/                    # stout.cu, links.cu, from_bridge.cu
│   ├── multigrid/                # interpolation.cu, coarse_op.cu, block_linalg.cu, levels.cu, sap.cu, dense.cu
│   └── linalg/blas.cu
└── tests/                        # test_mdwf_dslash.cu, test_mdwf_alpha.cu, example_dslash.c, example_several_processes.c, gauge_from_bridge.cu
```

---

## 2. What is checked

Checked against the CPU operators of RutticeQCD to 1e-13 (`tests/cuda_bridge.rs` there, feature
`cuda-bridge`) in double precision, and to what single precision allows in single precision,
for periodic, antiperiodic and Dirichlet boundaries:

- `bridge_cuda_hop` (and its parts on several processes): the Wilson operator D and D^dag
  (`from` = in at -kappa), the clover operator (with its blocks), and the hops of all three.
- `bridge_cuda_clover_term`, `bridge_cuda_clover_blocks`: the block of the clover operator within
  a site (or its inverse), and the blocks made of the links.
- `bridge_cuda_mdwf_dslash`: the Möbius domain-wall operator D.
- `bridge_cuda_hop`, `bridge_cuda_mdwf_fifth`, `bridge_cuda_fifth_gemm`: its parts, of which
  D^dag and the even-odd blocks D_pq, D_pq^dag, C, C^-1 and their adjoints are made, with
  Neff's alpha. `bridge_cuda_fifth_gemm` is a matrix product in the fifth dimension, in double
  precision on the tensor cores (hand-written `mma` PTX).
- `bridge_cuda_hop` with Ls = 1 and `bridge_cuda_clover_term` on the even or odd sites: the
  even-odd blocks of the Wilson and clover operators. `bridge_cuda_even_odd_copy`.
- `bridge_cuda_gamma5`; `bridge_cuda_blas_*`: axpy, scal, complex axpy and aypx, norm and
  inner product, and the rotation of a set of vectors (`bridge_cuda_blas_rotate_*`), for any
  number of vectors in one call; the Gram matrix of two sets (`bridge_cuda_blas_gram_*`, 37 × 6
  and 6 × 6 vectors) against the inner products of the pairs.
- `bridge_cuda_fifth_gemm_tf32_f32`: the product in the fifth dimension in TF32, to what TF32
  allows.
- The domain-wall multigrid (`multigrid/interpolation.cuh`): P folded on the fifth dimension, made from
  test vectors and orthonormalized on the device (`bridge_cuda_fold_fill_*`,
  `bridge_cuda_fold_orthonormalize`), the restriction and prolongation
  (`bridge_cuda_fold_restrict_*`, `bridge_cuda_fold_prolong_*`), with P in single or half
  precision; the coarse operators built on the device (`bridge_cuda_hop_aggregate_faces_*`, put together
  there by `bridge_cuda_coarse_unit_vectors_*` and `bridge_cuda_coarse_store_columns_*`), applied
  (`bridge_cuda_coarse_apply_*`, `bridge_cuda_coarse_gamma5_*`), the inverses of their blocks
  and |H_xx|^-1 (`bridge_cuda_blocks_inverse`, `bridge_cuda_blocks_abs_inverse_gamma5`); the
  four-dimensional fields of a five-dimensional one (`bridge_cuda_mdwf_walls_*`). The coarse
  correction on the device agrees with that of the CPU to 1e-9.
- The levels below the coarse lattice (`multigrid/levels.cuh`): their local vectors made
  orthonormal on the device (`bridge_cuda_level_basis_*`), the restriction and prolongation
  between levels (`bridge_cuda_level_restrict_*`, `bridge_cuda_level_prolong_*`), the operators
  of the levels by probing (`bridge_cuda_level_sources_*`, `bridge_cuda_level_probe_*`), then
  applied by `bridge_cuda_coarse_apply_*`, |B|^-1 of their blocks for the Pauli-Villars factor
  (`bridge_cuda_blocks_abs_inverse`), and the last level as a dense matrix
  (`bridge_cuda_dense_assemble`) inverted, or |H|^-1 of it, by cuSOLVER and cuBLAS
  (`multigrid/dense.cu`: `bridge_cuda_dense_inverse`, `bridge_cuda_dense_abs_inverse`, or some of their rows (`_rows`), of any
  size) and applied by `bridge_cuda_dense_apply_*`. Their test vectors, the V-cycle of the
  quark factor with the bootstrap of a level and the preconditioner of the Pauli-Villars
  factor agree with those of the CPU to 1e-12, with a last level of up to 1536 complex numbers
  in the test.
- The exact adjoint of a coarse operator (`bridge_cuda_coarse_adjoint_*`): its blocks and links
  conjugate-transposed and gathered from the sites the hops go to, an operator of its own; the
  coarse correction with the Pauli-Villars factor solved on it agrees with that of the CPU to
  1e-9.

- `bridge_cuda_gauge_from_bridge_*`: bit for bit the links RutticeQCD stores for its operators,
  and, through `tests/gauge_from_bridge.cu`, the results of Bridge++'s own operators on the same
  links (Section 4).

The operators are in the Dirac representation (gamma_4 diagonal). The domain-wall kernels
compute the plain operator, Neff's alpha = 1, with b5 and c5 the same at every s; Neff's Q, or
b and c that vary with s, are a matrix of `bridge_cuda_fifth_gemm` applied before them. The
host functions `bridge_cuda_neff_q` and `bridge_cuda_fifth_matrix` (from two Ls x Ls matrices
of P+ and P-, or from the dense 2 Ls x 2 Ls matrix) pack such matrices, and
`bridge_cuda_mdwf_dslash_alpha` applies D^(alpha) = D Q or its adjoint Q D^dag on one process;
`tests/test_mdwf_alpha.cu` calls them.

Each kernel is derived in `docs/implementation/KERNELS_NOTE.pdf` of RutticeQCD.

Conventions:

- All public symbols are `extern "C"` with the prefix `bridge_cuda_*` (`include/bridge_cuda.h`);
  the kernels are templates in `namespace bridge_cuda`.
- Fields are in blocks of 32 sites (`base/field_layout.cuh`); a field on the even or
  odd sites has site (x, y, z, t) at x/2 + (nx/2)(y + ny (z + nz t)).
- Reductions (plaquette, norms, dot products) are deterministic tree reductions, and no kernel
  uses atomics. The linear algebra of sets of vectors (`linalg/blas.cu`) reduces in two stages
  on the device, in double precision for either field precision, and brings only the results
  to the host (page-locked, one wait for the stream); the fused operations of `Vector`
  (`axpy_norm_sqr`, `xpay_norm_sqr_dot`, `dot_norms`, `xpay`, `axpy2`, `axpy_aypx`,
  `scale_axpy2_norm_sqr`) are one pass each.
- The coarse operator (`coarse_apply_kernel`, `multigrid/coarse_op.cuh`) has a warp for each
  row of a site's matrices, its lanes the columns, so that a warp reads a row as one stretch of
  memory; the lanes' parts of a row are added in a fixed order. Eight vectors share one read of
  the matrices. Its exact adjoint
  (`coarse_adjoint_apply_kernel`) is applied from the operator's own blocks and links, the
  warps' sums added in the order of the warps.
- The coarse operator of the domain-wall multigrid is made and kept on the device: P† of each
  hop and of the block goes into the matrices there (`coarse_store_columns_kernel`), and only
  the tables of the coarse lattice come from the host.
- The Gram matrix of two sets of vectors (`blas_gram_kernel`, `linalg/blas.cuh`) is made by
  tiles of 4 × 4 pairs, in double precision and in a fixed order.
- Memory (`base/alloc.cuh`): the scratch of `multigrid/dense.cu` comes from the stream-ordered
  pool on the caller's stream (`cudaMallocAsync`); the reduction buffers that `linalg/blas.cu`
  keeps between calls, for each host thread and device, are `cudaMalloc`. If the device
  refuses, what the pool keeps unused is given back and the allocation tried once more.

How these choices came about, with the measurements, is in `HISTORY.md`.

---

## 3. Building

The library needs a GPU of compute capability 8.0 or above and CUDA with cuSOLVER and cuBLAS.

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES="80;86;90" -DCMAKE_INSTALL_PREFIX=$HOME/opt/bridge_cuda
cmake --build build -j
cmake --install build
```

The sources are compiled once for both libraries:
- Shared library: `libbridge_cuda.so`
- Static library: `libbridge_cuda_static.a` (the device code linked in, for a linker other
  than nvcc)

`cmake --install` puts them in `lib/` and the public header in `include/` (`bridge_cuda.h` and
the `base/types.h` and `base/constant.h` it includes). A C or C++ program includes
`bridge_cuda.h` and links `-lbridge_cuda` (or the static library with `-lcudart -lcusolver
-lcublas -lstdc++`). 

`tests/example_dslash.c` is a complete program in C. It applies the domain-wall operator on
unit links, where the result is known exactly, and compares. Its calls are:

```c
const BridgeCudaMdwfParams params = {.M5 = 1.0, .mass = 0.01, .b5 = 1.5, .c5 = 0.5};
const BridgeCudaGeometry geom = {
    .dims = {4, 4, 4, 8}, .Ls = LS, .bc = {1, 1, 1, 1}, .vol = 512, .link_rows = 3};
/* d_in, d_out: vol * LS * 24 doubles; d_links: vol * 72 doubles (cudaMalloc) */
bridge_cuda_mdwf_dslash_f64(d_out, d_in, d_links, &geom, &params, 1, stream);
cudaStreamSynchronize(stream);
```

The cmake build makes it as `example_dslash`.

## 4. Calling it from Bridge++

The spinor fields of `lib_alt_Accel` (`AField<REALTYPE, ACCEL>`) in the Dirac representation
have the layout of the kernels here: `AFopr_Wilson` for Ls = 1, and the even or odd sites of
`AFopr_Domainwall_5din_eo`. Their device pointers are passed as they are. The links differ, and
`bridge_cuda_gauge_from_bridge_*` converts them on the device. With n % 32 the place in a block
and k = 2 (3 a + b) + (re, im) the real of element (a, b):

| Links | Place of real k of U_mu(x) |
|---|---|
| here, `link_rows` = R | (x % 32) + 32 (6 R mu + k + 24 R floor(x / 32)), k < 6 R |
| `AIndex_lex` | (n % 32) + 32 (k + 18 floor(n / 32)), n = x + V_pad mu |
| `AIndex_eo` | the same with n = floor(x / 2) + (ieo + 2 mu) V / 2 |

x is the lexical number of the site and V the local volume (V_pad: rounded up to a multiple of
32). ieo is 0 for an even and 1 for an odd site of the whole lattice. Both indices of Bridge++
store the links without the boundary signs, which `BridgeCudaGeometry.bc` gives here.

```c
const BridgeCudaGaugeLinkDims dims = {{Nx, Ny, Nz, Nt}, {0, 0, 0, 0}};
bridge_cuda_gauge_from_bridge_f64(d_links, d_Ueo, &dims, BRIDGE_CUDA_BRIDGE_EVEN_ODD,
                                  index_eo.ieo_origin(), geom.link_rows, stream);
```

`tests/gauge_from_bridge.cu` checks this against Bridge++. `tests/bridge_gauge_dump.cpp`,
compiled in the build tree of Bridge++, writes the links in both layouts and what
`AFopr_Wilson` and `AFopr_Domainwall_5din_eo` make of random spinors. The test converts the
links and applies the hops here to the same spinors.

### On several processes

The kernels do not communicate. The caller owns the buffers and moves them by MPI, NCCL or NVSHMEM.
One hop is

```c
for (int f = 0; f < 8; ++f)                                       /* f = mu forward, 4 + mu backward */
    if (info.do_comm[f % 4])
        bridge_cuda_hop_pack_f64(d_send[f], d_in, d_links, &geom, mass, b5, c5,
                                 dagger, in_even_odd, f, vectors, stream);
cudaStreamSynchronize(stream);                                    /* MPI reads d_send from here on */
/* start: d_send[f] to the neighbor across face f, which receives it in d_recv[(f + 4) % 8] */
bridge_cuda_hop_comm_f64(d_out, d_in, d_links, d_from, NULL, &geom, 0.5, mass, b5, c5, dagger,
                         out_even_odd, vectors, &info, BRIDGE_CUDA_BULK_SITES, stream);
/* wait until every d_recv has arrived */
bridge_cuda_hop_comm_f64(d_out, d_in, d_links, d_from, NULL, &geom, 0.5, mass, b5, c5, dagger,
                         out_even_odd, vectors, &info, BRIDGE_CUDA_BOUNDARY_SITES, stream);
```

- `geom.dims` is the local lattice, with even extents.
- A buffer holds 12 Ls vectors n reals, where n is the number of sites of the face. On the even or
  the odd sites n is half of that. Allocate the buffers once for the largest number of vectors.
- `info.d_recv` are the receive buffers. `info.do_comm[mu]` is 1 where mu is cut.
- `info.bc[f]` is the factor of the boundary where the face lies on the edge of the global lattice,
  and 1 elsewhere.
- `info.d_boundary` lists the sites of the output with x_mu = 0 or x_mu = L_mu - 1 in a direction
  that is cut. The sites are numbered as in the output field.
- With two processes in a direction both faces go to the same process. MPI needs a tag for each face.
  NCCL matches by order, so receive in the order in which the neighbor sends.

`src/backend/cuda_bridge/exchange.rs` of RutticeQCD does this with each of MPI and NCCL.
`tests/example_several_processes.c` runs the hop and the smearing below on one GPU, the process its own
neighbor. It checks them bit for bit against the uncut lattice and needs no MPI, so it is a start for
a caller of one's own.

**Stout smearing.** `bridge_cuda_stout_step` reads links of 3 rows in double precision, as
`bridge_cuda_gauge_from_bridge_f64` writes them with `link_rows = 3`. Its result has the same layout,
so the hops take it with `geom.link_rows = 3`. On one process `dims.depth` is 0. On several processes
the links are first extended by one layer on both sides of every cut direction (`dims.depth[mu] = 1`):

```c
bridge_cuda_links_extend(d_ext, d_u, &dims, stream);
for (int mu = 0; mu < 4; ++mu) {                                  /* one direction after the other */
    if (dims.depth[mu] == 0) continue;
    const int L = dims.local[mu];
    bridge_cuda_links_comm_layers(d_send_back, d_ext, mu, 1, 1, &dims, stream);
    bridge_cuda_links_comm_layers(d_send_ahead, d_ext, mu, L, 1, &dims, stream);
    cudaStreamSynchronize(stream);
    /* d_send_back to the neighbor behind, which receives it in d_from_ahead;
       d_send_ahead to the neighbor ahead, which receives it in d_from_behind; wait for both */
    bridge_cuda_links_comm_layers(d_from_ahead, d_ext, mu, L + 1, 0, &dims, stream);
    bridge_cuda_links_comm_layers(d_from_behind, d_ext, mu, 0, 0, &dims, stream);
}
bridge_cuda_stout_step(d_v, d_ext, &dims, rho, stream);
```

- The directions must not travel together. The layers of a direction contain the extension of the
  directions before it, and that fills the corners the staples read. With all directions sent at once
  only links near the corners are wrong, and nothing reports it.
- `d_ext` has the extents `local + 2 depth`, its sites padded to whole blocks of 32, with 72 reals per
  site. A buffer holds the sites of the extended lattice with one value of x_mu, padded and stored in
  the same way.
- Every smearing step repeats the exchange. To check it, compare each smeared link with that of one
  process.

### Mistakes the library cannot detect

These give wrong numbers without an error:

- **Boundaries.** `geom.bc` is +1 for periodic, -1 for antiperiodic, and 0 for open. A structure
  filled with zeros has open boundaries. The links must not contain the sign as well, since -1
  twice is periodic. On several processes `BridgeCudaCommInfo.bc` holds the factor of each face.
- **Links.** The links of Bridge++ need `bridge_cuda_gauge_from_bridge_*`. `geom.link_rows` must be
  the number of rows stored. With 2 rows the third is rebuilt, so the links must be in SU(3).
- **Representation.** The spinors are in the Dirac representation.
- **kappa.** `bridge_cuda_hop_*` takes -kappa for Wilson, +kappa for clover, and 0.5 for domain-wall
  fermions.
- **Even and odd.** `out_even_odd` is the parity of the output. `in_even_odd` of
  `bridge_cuda_hop_pack_*` is that of the input.
- **Neff's alpha.** `bridge_cuda_mdwf_dslash_*` is the operator with alpha = 1.
- **Matrices of the fifth dimension.** `bridge_cuda_fifth_matrix_*` takes its two matrices by rows,
  `bridge_cuda_fifth_matrix_dense_*` its one matrix by columns.
- **Large fields.** The kernels of the fermions index one vector with an `int`, so it holds at most
  2^31 - 1 reals: sites times Ls times 24, the sites padded to whole blocks. RutticeQCD refuses a
  larger one. Split the lattice over more processes.
- **Errors of CUDA.** Functions that return `void` launch and return. Check `cudaGetLastError`, and
  synchronize the stream before the host reads a result.

A comparison with an operator of Bridge++ on random links and a random spinor finds the wrong
numbers. Use antiperiodic boundaries and the b, c and alpha of the run. `tests/example_dslash.c` has
unit links and periodic boundaries, so it does not test these points.

## 5. License

GPL-3.0-or-later (`LICENSE`), as RutticeQCD.
