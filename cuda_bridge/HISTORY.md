# History of bridge_cuda

Changes of the device code whose reasons are measurements. The conventions they led to are in
`README.md`.

- On the GPU the domain-wall multigrid on 28^4 and 24^3x48 gave different last digits from run
  to run, from the first round of the bootstrap on. A data race is the likely cause, fixed on
  2026-10-19: in the Jacobi kernel of `|H_xx|^-1` (`multigrid/block_linalg.cuh`,
  `blocks_abs_inverse_kernel`) thread p overwrote a_pq while the other warps of the
  block (dim > 32) could still be reading it. It never showed in the runs on an RTX 3080 (12^4,
  81 coarse sites: the same bit for bit with and without the fix), but it does there on 2592
  random blocks of dim 64 (up to 6e-2 apart, 2026-10-20). With the fix (cbe655b) two runs of
  24^3x48 on the GPU gave the same 29 checksums, for both domain-wall setups (2026-10-19).
- The coarse operator (`coarse_apply_kernel`, `multigrid/coarse_op.cuh`) has a warp for each row of
  a site's matrices, its lanes the columns, so that a warp reads a row as one stretch of
  memory; the matrices stay row-major. A thread for each row (until 2026-10-20) read the rows
  of a warp 2 dim reals apart: on an RTX 3080, 2592 sites of dim 64 (24^3x48 in blocks of 4^4),
  diagonal block and eight links, 3.59 ms against 1.13 ms now in single precision (1.13 ms is
  675 GB/s of matrices), 14.4 ms against 3.10 ms in double. The lanes' parts of a row are added
  in a fixed order, so runs still agree bit for bit with each other, but not with runs before
  that change from the first bootstrap vector on (the coarse sums are added in another order);
  12^4 then needed 14 outer iterations instead of 15.
- The exact adjoint of a coarse operator for the regularized solve (`coarse_adjoint_apply_kernel`,
  `multigrid/coarse_op.cuh`) is applied from the operator's own blocks and links: a warp reads rows as
  `coarse_apply_kernel` does and adds conj(M[k][c]) v_k into column c, and the warps' sums are
  added in the order of the warps (no atomics). Against the copy of the adjoint it agrees to
  2e-16 to 6e-16 in double and 1e-7 to 3e-7 in single precision, three runs are the same bit for
  bit, and on 24^3x48 (configuration 1, setup S, m = 0.001) the device peak of the run falls from
  21.06 to 20.11 GB (that of the setup from 17.73 to 16.78 GB), the solve 28 against 29 outer iterations, 13.5 s against 13.8 s (2026-11-01).
- The fields of the Rust side (`DeviceBuffer`) come from the stream-ordered memory pool of the
  device (`cudaMallocAsync`, freed by `cudaFreeAsync` on the default stream, on which every
  kernel runs), set to keep what is freed; until 2026-10-20 every field was a `cudaMalloc` of
  its own and freeing one waited for the device. The scratch of `multigrid/dense.cu` comes
  from the same pool on the caller's stream (`bridge_cuda::malloc_async_or_trim`); the
  reduction buffers that `linalg/blas.cu` keeps between calls are `cudaMalloc`
  (`bridge_cuda::malloc_or_trim`). Both are in `base/alloc.cuh`: if the device refuses, what
  the pool keeps unused is given back and the allocation tried once more, as the Rust side
  does for its own.
  Under WSL the device takes more than it has (it pages to the host), so that path has not
  been seen to run.
- The coarse operator of the domain-wall multigrid is made and kept on the device: P† of each
  hop and of the block goes into the matrices there (`coarse_store_columns_kernel`, the links in the
  precision of the coarse solves), and only the tables of the coarse lattice come from the host
  (until 2026-10-20 the matrices went to the host for every batch of components and back).
- The Gram matrix of two sets of vectors (`blas_gram_kernel`, `linalg/blas.cuh`) is made by
  tiles of 4 × 4 pairs, in double precision and in a fixed order, so a vector is read once for
  every four of the other set.
