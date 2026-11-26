// D3Q19 线性化 BGK、半格反弹、沿体力方向的镜像周期延拓。
// tau=1 时碰撞后分布只由四个矩决定；无需在内存中储存 19 个分布。
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace {
struct Move { int z, y, x; double w; };
static constexpr Move V[9] = {{1,0,0,1./18},{0,1,0,1./18},{0,0,1,1./18},
    {1,1,0,1./36},{1,-1,0,1./36},{1,0,1,1./36},{1,0,-1,1./36},
    {0,1,1,1./36},{0,1,-1,1./36}};
struct alignas(32) Moment { double r, z, y, x; };
struct Links { std::array<int,18> n; };
static constexpr double F = 1e-7;
static constexpr double NU = 1./6.;
// -1 表示反弹；镜像 j 的编码为 -j-2。镜面处 rho 与横向动量反号。
inline int mirror(int i) { return -i-2; }

struct Grid {
    int nz, ny, nx;
    bool periodic_x;
    std::vector<int> ids, planes;
    std::vector<Links> links;
    std::vector<int> flux_at[2];

    Grid(const std::uint8_t* p, int z, int y, int x, bool xp)
        : nz(z), ny(y), nx(x), periodic_x(xp), ids(z*y*x, -1) {
        for (int i=0; i<z*y*x; ++i) if (p[i]) {
            ids[i] = static_cast<int>(planes.size());
            planes.push_back(i/(y*x));
        }
        links.resize(planes.size());
        for (int i=0; i<z*y*x; ++i) if (ids[i] >= 0) {
            int iz=i/(ny*nx), iy=(i/nx)%ny, ix=i%nx;
            int k=ids[i];
            for (int a=0; a<9; ++a) for (int sign: {1, -1}) {
                const Move v=V[a];
                const int dz=sign*v.z, dy=sign*v.y, dx=sign*v.x;
                int j=at(iz+dz,iy+dy,ix+dx);
                if (j>=0 && std::abs(dz)+std::abs(dy)+std::abs(dx)==2) {
                    // Face-connected corner rule; reciprocal for the two endpoint voxels.
                    const bool pass = (dz && at(iz+dz,iy,ix)>=0) ||
                                      (dy && at(iz,iy+dy,ix)>=0) ||
                                      (dx && at(iz,iy,ix+dx)>=0);
                    if (!pass) j=-1;
                }
                if (j>=0 && (iz+dz<0 || iz+dz>=nz)) j=mirror(j);
                // 2a 为流入 +v_a 所对应的上游节点，即坐标 i-v_a。
                links[k].n[2*a+(sign==1)] = j;
            }
        }
    }

    int at(int z, int y, int x) const {
        if (y<0 || y>=ny) return -1;
        if (x<0 || x>=nx) {
            if (!periodic_x) return -1;
            x=(x+nx)%nx;
        }
        if (z<0) z=-1-z;
        if (z>=nz) z=2*nz-1-z;
        return ids[(z*ny+y)*nx+x];
    }
};

template<int Z, int Y, int X>
inline double pdf(const Moment& m) {
    return m.r + 3.*(Z*(m.z+F) + Y*m.y + X*m.x);
}

template<int Z, int Y, int X>
inline double incoming(const Moment* u, int s, const Moment& self) {
    if (s>=0) return pdf<Z,Y,X>(u[s]);
    if (s==-1) return pdf<-Z,-Y,-X>(self);
    const Moment& m=u[-s-2];
    return -m.r+3.*(Z*(m.z+F)-Y*m.y-X*m.x);
}

template<int K, int Z, int Y, int X>
inline void pair_into(Moment& out, const Moment* u, const Moment& self, const Links& ln) {
    constexpr double w=V[K].w;
    const double plus=incoming<Z,Y,X>(u,ln.n[2*K],self);
    const double minus=incoming<-Z,-Y,-X>(u,ln.n[2*K+1],self);
    out.r += w*(plus+minus);
    const double d=w*(plus-minus);
    out.z += Z*d;
    out.y += Y*d;
    out.x += X*d;
}

void sweep(const Grid& g, const Moment* oldp, Moment* newp) {
    const int n=g.planes.size();
    for (int i=0; i<n; ++i) {
        const Moment& a=oldp[i];
        const Links& l=g.links[i];
        Moment b{a.r/3.,0.,0.,0.};
        pair_into<0,1,0,0>(b,oldp,a,l);
        pair_into<1,0,1,0>(b,oldp,a,l);
        pair_into<2,0,0,1>(b,oldp,a,l);
        pair_into<3,1,1,0>(b,oldp,a,l);
        pair_into<4,1,-1,0>(b,oldp,a,l);
        pair_into<5,1,0,1>(b,oldp,a,l);
        pair_into<6,1,0,-1>(b,oldp,a,l);
        pair_into<7,0,1,1>(b,oldp,a,l);
        pair_into<8,0,1,-1>(b,oldp,a,l);
        newp[i]=b;
    }
}

// Axial flux of the actually streamed distributions. Opposite equilibria cancel
// on every allowed link; the impermeable links carry exactly zero net mass.
void section_flux(const Grid& g, const Moment* u, double* q) {
    std::fill(q,q+g.nz+1,0.);
    for (std::size_t i=0; i<g.planes.size(); ++i) {
        const int z=g.planes[i];
        const Moment& a=u[i];
        for (int k: {0,3,4,5,6}) {
            const Move v=V[k];
            const int sj=g.links[i].n[2*k+1];
            if (sj!=-1) {
                const Moment& b=u[sj>=0?sj:-sj-2];
                const double flip=sj>=0?1.:-1.;
                q[z+1] += v.w*(a.r-flip*b.r+3.*(a.z+b.z+2*F +
                           v.y*(a.y+flip*b.y)+v.x*(a.x+flip*b.x)));
            }
            if (z==0) {
                const int sk=g.links[i].n[2*k];
                if (sk<=-2) {
                    const Moment& b=u[-sk-2];
                    q[0] += v.w*(-b.r-a.r+3.*(a.z+b.z+2*F +
                               v.y*(a.y-b.y)+v.x*(a.x-b.x)));
                }
            }
        }
    }
}
} // namespace

// out: permeability, maximum sectional imbalance/mean, relative drift, steps,
// convergence flag, maximum absolute linearized pressure/density perturbation.
extern "C" int run_lbm(const std::uint8_t* p, int nz, int ny, int nx,
                       int periodic_x, int every, int maxstep, double dtol,
                       double qtol, double* out, double* q) {
    if (nz<2 || ny<2 || nx<2 || every<1 || maxstep<every) return -1;
    Grid g(p,nz,ny,nx,periodic_x!=0);
    if (g.planes.empty()) return -2;
    std::vector<Moment> a(g.planes.size()), b(g.planes.size());
    double prev=std::numeric_limits<double>::quiet_NaN(), mean=0., mis=0., drift=0.;
    int streak=0, step=0;
    for (step=1; step<=maxstep; ++step) {
        sweep(g,a.data(),b.data());
        a.swap(b);
        if (step%every!=0 && step!=maxstep) continue;
        section_flux(g,a.data(),q);
        mean=std::accumulate(q,q+nz+1,0.)/(nz+1);
        if (!std::isfinite(mean)) return -3;
        const double norm=std::max(std::abs(mean),1e-30);
        mis=0.;
        for (int j=0; j<nz+1; ++j) mis=std::max(mis,std::abs(q[j]-mean)/norm);
        drift=std::abs(mean-prev)/norm;
        if (mean>0 && mis<=qtol && drift<=dtol) ++streak; else streak=0;
        if (streak>=2) break;
        prev=mean;
    }
    double perturb=0.;
    for (const Moment& m:a) perturb=std::max(perturb,std::abs(m.r));
    out[0]=NU*mean/(ny*nx*F);
    out[1]=mis;
    out[2]=drift;
    out[3]=std::min(step,maxstep);
    out[4]=streak>=2;
    out[5]=perturb;
    return 0;
}
