"""PyCUDA implementation of strain_profiles, using double precision throughout."""
from __future__ import division

import numpy as np

from ImageD11.forward_model.strain_profiles import fragments

__author__ = 'Haixing Fang'
__email__ = 'haixingfang868@gmail.com'


_SOURCE = r"""
#ifndef NCOMP
#define NCOMP 6
#endif
#ifndef __CUDACC_RTC__
#include <math.h>
#endif

__device__ double dot3(const double *a, const double *b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

__device__ double column(const double *a, const double *b) {
    return a[0]*b[0]+a[3]*b[1]+a[6]*b[2];
}

__device__ double wrap(double x) {
    return x-360.*floor((x+180.)/360.);
}

__global__ void project(int count, const double *events, const int *ids,
                        const double *inv, const double *p, double *coords,
                        double *jac, int derivative, int *error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    const double *e=events+10LL*i, *det=p+9;
    const double *a=inv+9LL*ids[i]*(NCOMP==9 && derivative ? 10 : 1);
    double g[3], q[3];
    for(int j=0;j<3;j++) g[j]=dot3(a+3*j,e);
    for(int j=0;j<3;j++) q[j]=dot3(p+3*j,g);
    double lambda=p[18], target=-0.5*lambda*dot3(q,q), radius=hypot(q[0],q[1]);
    if(fabs(target)>=radius) {atomicExch(error,1); return;}
    double rad=57.29577951308232;
    double angle=e[8]*acos(target/radius)-atan2(q[1],q[0]);
    angle=e[9]+wrap((angle-e[9])*rad)/rad;
    double c=cos(angle), s=sin(angle), trans=s*q[0]+c*q[1];
    double shift=-e[6]*s-e[7]*c;
    double ray[3]={1.+lambda*target,lambda*trans,lambda*q[2]};
    double hit[3]={e[3]*c-e[4]*s-p[19],e[3]*s+e[4]*c+shift-p[20],e[5]-p[21]};
    double denom=column(det,ray);
    if(fabs(denom)<1.e-10) {atomicExch(error,1); return;}
    double dist=-column(det,hit)/denom;
    if(dist<=0.) {atomicExch(error,1); return;}
    for(int j=0;j<3;j++) hit[j]+=dist*ray[j];
    double *out=coords+4LL*i;
    out[0]=p[26]+1000.*shift;
    out[1]=angle*rad;
    out[2]=p[22]+p[24]*column(det+1,hit);
    out[3]=p[23]+p[25]*column(det+2,hit);
    if(!derivative) return;
#if NCOMP == 6
    const int ii[6]={0,1,2,0,0,1}, jj[6]={0,1,2,1,2,2};
#endif
    for(int k=0;k<NCOMP;k++) {
        double dg[3], dq[3];
#if NCOMP == 9
        for(int j=0;j<3;j++) dg[j]=dot3(a+9*(k+1)+3*j,e);
#else
        int l=ii[k], m=jj[k];
        for(int j=0;j<3;j++)
            dg[j]=-a[3*j+l]*g[m]-(l==m ? 0. : a[3*j+m]*g[l]);
#endif
        for(int j=0;j<3;j++) dq[j]=dot3(p+3*j,dg);
        double dt=-lambda*dot3(q,dq), da=(c*dq[0]-s*dq[1]-dt)/trans;
        double dm=(-e[6]*c+e[7]*s)*da;
        double d[3]={dist*lambda*dt-(e[3]*s+e[4]*c)*da,
                     dist*lambda*(s*dq[0]+c*dq[1]+target*da)+(e[3]*c-e[4]*s)*da+dm,
                     dist*lambda*dq[2]};
        double factor=column(det,d)/denom;
        for(int j=0;j<3;j++) d[j]-=factor*ray[j];
        double *grad=jac+4LL*NCOMP*i+k;
        grad[0]=1000.*dm;
        grad[NCOMP]=rad*da;
        grad[2*NCOMP]=p[24]*column(det+1,d);
        grad[3*NCOMP]=p[25]*column(det+2,d);
    }
}

__global__ void profiles(int start, int n, int terms, int adjoint,
                         const double *obs, const int *limits, const double *initial,
                         const double *coords, const double *jac, const int *ids,
                         const double *basis, const double *occupancy, const double *p,
                         const double *measured, double *values, double *gradient,
                         double *matrix, const double *root, int weighted) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=n) return;
    int i=start+row;
    const double *o=obs+(long long)OBS_WIDTH*i;
    double sw=p[1], sf=p[2], ss=p[3], amplitude=1.;
#if OBS_WIDTH == 8
    sw=o[4]; sf=o[5]; ss=o[6]; amplitude=o[7];
#endif
    double value=0., local_grad[NCOMP];
    double weight=1.;
    if(weighted && terms) weight=root[i];
    if(terms) {
        matrix[row]=weight;
        matrix[n+row]=measured[i];
        for(int k=0;k<terms*6;k++) matrix[(k+3)*n+row]=0.;
    }
    for(int j=limits[2*i];j<limits[2*i+1];j++) {
        const double *u=initial+4LL*j, *a=coords+4LL*j;
        if(fabs(wrap(u[1]-o[1]))>p[4]) continue;
        double dy=u[2]-o[2], dz=u[3]-o[3];
        if(dy*dy+dz*dz>p[5]*p[5]) continue;
        int v=ids[j];
        double t=(o[0]-a[0])/p[0], w=wrap(o[1]-a[1]);
        double f=(o[2]-a[2])/sf, s=(o[3]-a[3])/ss;
        double beam=amplitude*exp(-0.5*(t*t+f*f+s*s)), rock, slope;
        if(p[6]==0.) {
            rock=exp(-0.5*w*w/(sw*sw));
            slope=rock*w/(sw*sw);
        } else {
            double lo=(w-p[6]/2.)/sw, hi=(w+p[6]/2.)/sw;
            rock=0.5*(erf(hi/sqrt(2.))-erf(lo/sqrt(2.)));
            slope=(exp(-0.5*lo*lo)-exp(-0.5*hi*hi))/(2.5066282746310005*sw);
        }
        if(adjoint==1) {
            atomicAdd(gradient+v,values[i]*beam*rock);
            continue;
        }
        double amp=occupancy[v]*beam;
        if(!adjoint) value+=amp*rock;
        if(terms || adjoint>=2) {
            for(int k=0;k<NCOMP;k++) {
                const double *d=jac+4LL*NCOMP*j+k;
                double local=amp*(rock*(t/p[0]*d[0]+f/sf*d[2*NCOMP]+s/ss*d[3*NCOMP])+slope*d[NCOMP]);
                if(adjoint==2) value+=local*gradient[1LL*NCOMP*v+k];
                else if(adjoint==3) atomicAdd(gradient+1LL*NCOMP*v+k,local*values[i]);
                else if(adjoint==4) {
                    local_grad[k]=local;
                    for(int l=0;l<=k;l++) atomicAdd(gradient+(1LL*NCOMP*v+k)*NCOMP+l,values[i]*local*local_grad[l]);
                } else {
                    for(int m=0;m<terms;m++) {
                        double b=basis[v*terms+m];
                        if(b!=0.) matrix[(3+6*m+k)*n+row]+=weight*local*b;
                    }
                }
            }
        }
    }
    if(!adjoint || adjoint==2) values[i]=value;
    if(terms) matrix[2*n+row]=weight*value;
}

// One block per reflection fragment and pair of columns.
__global__ void gram(int n, int dim, const double *matrix, const int *ranges, double *out) {
    int a=blockIdx.x%dim, b=blockIdx.x/dim, k=blockIdx.y, t=threadIdx.x;
    if(a>b) return;
    __shared__ double tmp[128];
    double sum=0.;
    for(int i=ranges[2*k]+t;i<ranges[2*k+1];i+=128)
        sum+=matrix[a*n+i]*matrix[b*n+i];
    tmp[t]=sum;
    __syncthreads();
    for(int step=64;step>0;step/=2) {
        if(t<step) tmp[t]+=tmp[t+step];
        __syncthreads();
    }
    if(t==0) {
        out[(k*dim+a)*dim+b]=tmp[0];
        out[(k*dim+b)*dim+a]=tmp[0];
    }
}
"""


class DeviceProfiles(object):
    """Own one grain's event, observation and bounded Jacobian work buffers."""

    def __init__(self, data, basis, width=6):
        try:
            import pycuda.driver as cuda
            import pycuda.autoinit
            from pycuda.compiler import SourceModule
        except ImportError:
            raise RuntimeError("backend='cuda' requires PyCUDA and a CUDA device")
        if cuda.Context.get_device().compute_capability() < (6, 0):
            raise RuntimeError('Double precision occupancy accumulation requires compute capability >= 6.0')
        self.cuda = cuda
        self.width = width
        obs_width = data['obs'].shape[1]
        if obs_width not in (4, 8):
            raise ValueError('Expected raw or merged profile observations.')
        self.module = SourceModule('#define NCOMP {}\n#define OBS_WIDTH {}\n'.format(width, obs_width) + _SOURCE)
        self.project = self.module.get_function('project')
        self.profile = self.module.get_function('profiles')
        self.gram = self.module.get_function('gram')
        self.cuts = data['cuts']
        self.ne, self.no = len(data['ids']), len(data['obs'])
        self.terms = basis.shape[1]
        self.dim = self.terms*6 + 3
        self.buffers = {}
        # Coordinates and local derivatives stay resident. Tile the much wider
        # per-pixel Jacobian and its small reflection Gram matrices.
        free = int(cuda.mem_get_info()[0]*0.8)
        arrays = dict((k, data[k]) for k in ('events', 'ids', 'geom', 'obs', 'initial',
                                              'limits', 'config', 'measured'))
        arrays['basis'] = basis
        self.nv = len(basis)
        self.weighted = np.int32('root' in data)
        if self.weighted:
            arrays['root'] = data['root']
        sizes = dict(coords=4*self.ne, jac=4*width*self.ne, values=self.no,
                     inv=(90 if width == 9 else 9)*self.nv,
                     occupancy=self.nv, gradient=width**2*self.nv, error=1)
        available = free - sum(a.nbytes for a in arrays.values()) - 8*sum(sizes.values())
        self.tile = min(self.no, 131072, available//(16*self.dim))
        self.groups = min(len(self.cuts)-1, 256, available//(16*(self.dim**2+1)))
        if self.tile < 1 or self.groups < 1:
            raise MemoryError('Insufficient free GPU memory for this grain and its profile derivatives')
        sizes.update(matrix=self.tile*self.dim, ranges=self.groups, gram=self.groups*self.dim**2)
        try:
            for key, a in arrays.items():
                dtype = np.int32 if key in ('ids', 'limits') else np.float64
                self.buffers[key] = cuda.to_device(np.ascontiguousarray(a, dtype=dtype))
            for key, n in sizes.items():
                self.buffers[key] = cuda.mem_alloc(int(n)*8)
        except Exception:
            self.close()
            raise

    def close(self):
        for allocation in self.buffers.values():
            allocation.free()
        self.buffers.clear()

    def _project(self, inverse, occupancy, derivative):
        b, cuda = self.buffers, self.cuda
        cuda.memcpy_htod(b['inv'], np.ascontiguousarray(inverse, dtype=float))
        cuda.memcpy_htod(b['occupancy'], np.ascontiguousarray(occupancy, dtype=float))
        cuda.memset_d32(b['error'], 0, 1)
        self.project(np.int32(self.ne), b['events'], b['ids'], b['inv'], b['geom'],
                     b['coords'], b['jac'], np.int32(derivative), b['error'],
                     block=(128, 1, 1), grid=((self.ne+127)//128, 1))
        if cuda.from_device(b['error'], (1,), np.int32)[0]:
            raise ValueError('Invalid diffraction projection on GPU')

    def linearize(self, inverse, occupancy):
        """Cache the event derivatives for the inner CG loop."""
        self._project(inverse, occupancy, True)
        return self.product(0, None)

    def product(self, mode, vector):
        """Apply a voxel operator with resident event derivatives and bounded output."""
        b, cuda = self.buffers, self.cuda
        size = (self.width**2 if mode == 4 else self.width)*self.nv
        if mode == 2:
            cuda.memcpy_htod(b['gradient'], np.ascontiguousarray(vector, dtype=float))
        elif mode >= 3:
            cuda.memcpy_htod(b['values'], np.ascontiguousarray(vector, dtype=float))
            cuda.memset_d32(b['gradient'], 0, 2*size)
        self._launch(0, self.no, 0, mode)
        if mode >= 3:
            return cuda.from_device(b['gradient'], (size,), np.float64)
        return cuda.from_device(b['values'], (self.no,), np.float64)

    def _launch(self, start, n, terms, mode):
        b = self.buffers
        self.profile(np.int32(start), np.int32(n), np.int32(terms), np.int32(mode),
                     b['obs'], b['limits'], b['initial'], b['coords'], b['jac'], b['ids'],
                     b['basis'], b['occupancy'], b['config'], b['measured'], b['values'],
                     b['gradient'], b['matrix'], b.get('root', b['measured']), self.weighted,
                     block=(128, 1, 1), grid=((n+127)//128, 1))

    def evaluate(self, inverse, occupancy, derivative, residual):
        b, cuda = self.buffers, self.cuda
        self._project(inverse, occupancy, derivative)
        if residual is not None:
            cuda.memcpy_htod(b['values'], np.ascontiguousarray(residual, dtype=float))
            cuda.memset_d32(b['gradient'], 0, 2*len(occupancy))
        moments = None
        if derivative:
            moments = np.zeros((len(self.cuts)-1, self.dim, self.dim))
        for start in range(0, self.no, self.tile):
            n = min(self.no-start, self.tile)
            self._launch(start, n, self.terms if derivative else 0, int(residual is not None))
            if derivative:
                pieces = list(fragments(self.cuts, start, start+n))
                for j in range(0, len(pieces), self.groups):
                    batch = np.asarray(pieces[j:j+self.groups], dtype=np.int32)
                    cuda.memcpy_htod(b['ranges'], np.ascontiguousarray(batch[:, 1:]))
                    self.gram(np.int32(n), np.int32(self.dim), b['matrix'], b['ranges'], b['gram'],
                              block=(128, 1, 1), grid=(self.dim**2, len(batch)))
                    moments[batch[:, 0]] += cuda.from_device(
                        b['gram'], (len(batch), self.dim, self.dim), np.float64)
        if residual is not None:
            return cuda.from_device(b['gradient'], (len(occupancy),), np.float64)
        return cuda.from_device(b['values'], (self.no,), np.float64), moments
