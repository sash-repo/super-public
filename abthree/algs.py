from fractions import Fraction as Fr
import itertools

def gl_mn(m, n):
    """gl(m|n) / sl / psl data: coords eps_1..m, delta_1..n"""
    N = m+n
    G = [[Fr(0)]*N for _ in range(N)]
    for i in range(m): G[i][i] = Fr(1)
    for j in range(n): G[m+j][m+j] = Fr(-1)
    def u(i): v=[Fr(0)]*N; v[i]=Fr(1); return v
    al = []; par = []
    for i in range(m-1): al.append([a-b for a,b in zip(u(i),u(i+1))]); par.append(0)
    al.append([a-b for a,b in zip(u(m-1),u(m))]); par.append(1)
    for j in range(n-1): al.append([a-b for a,b in zip(u(m+j),u(m+j+1))]); par.append(0)
    return al, G, par

def osp_a(a):
    a = Fr(a)
    G = [[-(1+a),0,0],[0,Fr(1),0],[0,0,a]]
    al = [[Fr(1),Fr(-1),Fr(-1)],[0,Fr(2),0],[0,0,Fr(2)]]
    return al, G, [1,0,0]

def ab3():
    # coords eps1,eps2,eps3,delta ; (delta,delta)=-3
    G = [[Fr(1),0,0,0],[0,Fr(1),0,0],[0,0,Fr(1),0],[0,0,0,Fr(-3)]]
    h = Fr(1,2)
    al = [[-h,-h,-h,h],[0,0,Fr(1),0],[0,Fr(1),Fr(-1),0],[Fr(1),Fr(-1),0,0]]
    return al, G, [1,0,0,0]

def ag2():
    # coords delta, eps1, eps2 ; eps3=-eps1-eps2 ; (eps_i,eps_i)=-2,(eps_i,eps_j)=1,(delta,delta)=2
    G = [[Fr(2),0,0],[0,Fr(-2),Fr(1)],[0,Fr(1),Fr(-2)]]
    al = [[Fr(1),Fr(-1),Fr(-1)],[0,Fr(1),0],[0,Fr(-1),Fr(1)]]
    return al, G, [1,0,0]

def osp_mn(m, n2):
    """osp(m|2n): coords eps_1..k (k=floor(m/2)), delta_1..n; (eps,eps)=1,(delta,delta)=-1"""
    n = n2//2; k = m//2; N = k+n
    G = [[Fr(0)]*N for _ in range(N)]
    for i in range(k): G[i][i]=Fr(1)
    for j in range(n): G[k+j][k+j]=Fr(-1)
    def u(i): v=[Fr(0)]*N; v[i]=Fr(1); return v
    al=[]; par=[]
    for j in range(n-1): al.append([a-b for a,b in zip(u(k+j),u(k+j+1))]); par.append(0)
    if k==0:
        al.append(u(k+n-1)); par.append(1)   # odd non-isotropic delta_n (osp(1|2n))
        return al,G,par
    al.append([a-b for a,b in zip(u(k+n-1),u(0))]); par.append(1)
    for i in range(k-1): al.append([a-b for a,b in zip(u(i),u(i+1))]); par.append(0)
    if m%2==1: al.append(u(k-1)); par.append(0)
    else: al.append([a+b for a,b in zip(u(k-2),u(k-1))]); par.append(0)
    return al,G,par
