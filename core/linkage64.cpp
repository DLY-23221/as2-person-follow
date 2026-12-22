// Exact integer 40 mm connected components. No subsampling or approximate joins.
#include <algorithm>
#include <cstdint>
#include <vector>

namespace {
int root(int* p, int i) {
    while (p[i] != i) {
        p[i] = p[p[i]];
        i = p[i];
    }
    return i;
}

bool linked(const int32_t* xyz, int a, int b, const int32_t* end) {
    for (int i = a ? end[a-1] : 0; i < end[a]; ++i) {
        for (int j = b ? end[b-1] : 0; j < end[b]; ++j) {
            int dx = xyz[3*i]-xyz[3*j], dy = xyz[3*i+1]-xyz[3*j+1], dz = xyz[3*i+2]-xyz[3*j+2];
            if (dx*dx + dy*dy + dz*dz <= 1600) return true;
        }
    }
    return false;
}
}

extern "C" int labels64(int n, int count, const int32_t* keys, const int32_t* xyz,
                        const int32_t* end, int32_t* labels) noexcept {
    // Sorted 20 mm voxels. With integer mm coordinates a separation of
    // three voxel indices implies at least 41 mm along that axis.
    if (n <= 0 || n > 11000 || count < n || count > 100000 || end[n-1] != count) return 0;
    int ymin=0, ymax=0, zmin=0, zmax=0;
    for (int i=0; i<n; ++i) {
        if (end[i] <= (i ? end[i-1] : 0) || end[i] > count) return 0;
        for (int j=0; j<3; ++j)
            if (keys[3*i+j] < -2048 || keys[3*i+j] > 2048) return 0;
        ymin=std::min(ymin,keys[3*i+1]); ymax=std::max(ymax,keys[3*i+1]);
        zmin=std::min(zmin,keys[3*i+2]); zmax=std::max(zmax,keys[3*i+2]);
    }
    const int nz=zmax-zmin+5, plane=(ymax-ymin+5)*nz;
    if (plane > 250000) return 0;
    try {
        // Only three x slices are live. Check x before reusing a ring slot.
        std::vector<int> grid(3*plane,-1);
        for (int i=0; i<n; ++i) {
            int x=keys[3*i], y=keys[3*i+1]-ymin+2, z=keys[3*i+2]-zmin+2;
            labels[i]=i;
            int r=i;
            for (int dx=0; dx<=2; ++dx) {
                int base=((x-dx+2052)%3)*plane+y*nz+z;
                for (int dy=-2; dy<=(dx ? 2 : 0); ++dy) {
                    for (int dz=-2; dz<=((dx || dy) ? 2 : -1); ++dz) {
                        int j=grid[base+dy*nz+dz];
                        if (j<0 || keys[3*j] != x-dx) continue;
                        int q=root(labels,j);
                        if (r==q || !linked(xyz,i,j,end)) continue;
                        labels[std::max(r,q)]=std::min(r,q);
                        r=std::min(r,q);
                    }
                }
            }
            grid[((x+2052)%3)*plane+y*nz+z]=i;
        }
        for (int i=0; i<n; ++i) labels[i]=root(labels,i);
        int next=0;
        for (int i=0; i<n; ++i) labels[i]=(labels[i]==i ? next++ : labels[labels[i]]);
        return 1;
    } catch (...) {
        return 0;
    }
}
