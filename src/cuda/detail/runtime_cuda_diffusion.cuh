// Private CUDA implementation detail. Included in the runtime translation unit.
static inline unsigned int grid_for( unsigned int total, unsigned int block )
{ return (total + block - 1) / block; }

static void enqueue_3D_LOD(gpu_field* g)
{
    const unsigned int nx=g->p.nx, ny=g->p.ny, nz=g->p.nz, ns=g->p.ns, nv=g->p.nv;
    const unsigned int B = 128;

    // 1) scalar decay for non-diffusing substrates
    if( g->nn > 0 )
        k_decay<<< grid_for(nv,B), B >>>( g->d_soa, nv, g->d_nodiff_subs, g->nn, g->d_nodiff_decay );

    if( g->nd > 0 )
    {
        // Layout notation: slots are (contiguous, mid, slow); each tagged with its
        // logical axis 0=x,1=y,2=z. Natural L0 = slots(x,y,z) extents(nx,ny,nz).

        // --- x-sweep in L0: x contiguous. lines = ny*nz, length nx ---
        k_thomas_axis<<< grid_for(ny*nz*g->nd, B), B >>>(
            g->d_soa, nv, ns, nx, ny*nz, g->d_denom_x, g->d_cx, g->d_c1, g->d_diff_subs, g->nd );

        // L0 (x,y,z) -> Ly (y,x,z): make y contiguous
        k_permute<<< grid_for(nv,B), B >>>( g->d_soa, g->d_tmp, nv, ns,
            nx,ny,nz, 0,1,2,   ny,nx,nz, 1,0,2 );
        // --- y-sweep on d_tmp: y contiguous. lines = nx*nz, length ny ---
        k_thomas_axis<<< grid_for(nx*nz*g->nd, B), B >>>(
            g->d_tmp, nv, ns, ny, nx*nz, g->d_denom_y, g->d_cy, g->d_c1, g->d_diff_subs, g->nd );
        // Ly (y,x,z) -> L0 (x,y,z)
        k_permute<<< grid_for(nv,B), B >>>( g->d_tmp, g->d_soa, nv, ns,
            ny,nx,nz, 1,0,2,   nx,ny,nz, 0,1,2 );

        // L0 (x,y,z) -> Lz (z,x,y): make z contiguous
        k_permute<<< grid_for(nv,B), B >>>( g->d_soa, g->d_tmp, nv, ns,
            nx,ny,nz, 0,1,2,   nz,nx,ny, 2,0,1 );
        // --- z-sweep on d_tmp: z contiguous. lines = nx*ny, length nz ---
        k_thomas_axis<<< grid_for(nx*ny*g->nd, B), B >>>(
            g->d_tmp, nv, ns, nz, nx*ny, g->d_denom_z, g->d_cz, g->d_c1, g->d_diff_subs, g->nd );
        // Lz (z,x,y) -> L0 (x,y,z)
        k_permute<<< grid_for(nv,B), B >>>( g->d_tmp, g->d_soa, nv, ns,
            nz,nx,ny, 2,0,1,   nx,ny,nz, 0,1,2 );
    }
    CUDA_CHECK( cudaGetLastError() );
}

void gpu_solve_3D_LOD(gpu_field* g)
{
    enqueue_3D_LOD(g);
    CUDA_CHECK( cudaDeviceSynchronize() );
}

bool gpu_backend_is_cuda() { return true; }

// =============================================================================
//  CPU FALLBACK  (no CUDA toolkit required)
// =============================================================================