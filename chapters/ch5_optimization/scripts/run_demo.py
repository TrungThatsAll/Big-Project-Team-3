"""Chạy từ repo root: python -m chapters.ch5_optimization.scripts.run_demo."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from chapters.ch5_optimization.mathml import (solve_transportation_lp, solve_cutting_stock_milp,
    closest_point_on_convex_polygon, polygon_to_halfspaces)
from chapters.ch5_optimization.src.convexity import sampled_jensen, hessian_convexity
from chapters.ch5_optimization.src.optimizers import gradient_descent, newton, equality_quadratic
from chapters.ch5_optimization.src.models import basic_lp, regression_loss, closest_polyhedron


def main() -> None:
    """Chạy minh họa, in nghiệm và vẽ đồ thị từ các kết quả đã tính."""
    target=Path(__file__).resolve().parents[1]/'figures'; target.mkdir(exist_ok=True)
    print('1. Nha xuat ban:',solve_transportation_lp([1000,800],[800,600],[[50,80],[100,40]]))
    funcs=[('quadratic',lambda x:float(x@x)),('PSD singular',lambda x:float(x[0]**2)),('affine',lambda x:float(2*x[0]-x[1])),('quartic',lambda x:float(np.sum(x**4))),('concave',lambda x:float(-x@x)),('saddle',lambda x:float(x[0]**2-x[1]**2))]
    for name,f in funcs:
        print('2.',name,'Jensen:',sampled_jensen(f,[-2,-2],[2,2],seed=42),'Hessian:',hessian_convexity(f,[[-1,1],[0,0],[1,-1]])[0])
    P,k,w=solve_cutting_stock_milp(10,[4,3],[30,50]); print('3. Cutting:',P[k>0],k[k>0],w)
    v=np.array([[1,1],[5,1],[6,4],[3,5],[1,3]])
    print('4. Polygon:',closest_point_on_convex_polygon([7,6],v))
    G,h=polygon_to_halfspaces(v)
    point,backend=closest_polyhedron([7,6],G,h)
    print('4. QP backend:',backend,'solution:',point)
    f=lambda x:float((x[0]-2)**2+2*(x[1]+1)**2)
    runs={}
    for mode in ['fixed','decay','backtracking']:
        for beta in [0.,.3]:
            label=f'{mode}, beta={beta}'
            runs[label]=gradient_descent(f,[4,3],step=.2,mode=mode,momentum=beta,max_iter=4000)
    runs['Newton']=newton(f,[4,3])
    for label,r in runs.items():
        print('5.',label,'iterations:',r.iterations,'converged:',r.converged,'loss:',r.losses[-1])
    x=np.linspace(0,5,100); y=np.linspace(-3,4,100); X,Y=np.meshgrid(x,y)
    fig,ax=plt.subplots(figsize=(8,6)); ax.contour(X,Y,(X-2)**2+2*(Y+1)**2,levels=14)
    for label,r in runs.items(): ax.plot(r.path[:,0],r.path[:,1],'.-',ms=2,label=label)
    ax.set(xlabel='x1',ylabel='x2',title='Optimization paths'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(target/'convergence_paths.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for label,r in runs.items(): ax.semilogy(np.maximum(r.losses,1e-16),label=label)
    ax.set(xlabel='Iteration',ylabel='Loss',title='Convergence comparison'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(target/'loss_comparison.png',dpi=160); plt.close(fig)
    print('6. Lagrange:',equality_quadratic(2*np.eye(2),[0,0],[[1,1]],[1]))
    point,val=basic_lp(); print('7. LP:',point,val)
    poly=np.array([[0,0],[2,0],[2,2],[1,3],[0,3],[0,0]])
    fig,ax=plt.subplots(figsize=(6,5)); ax.fill(poly[:,0],poly[:,1],alpha=.3,label='Feasible region'); ax.plot(*point,'ro',label='Optimum (2,2)'); ax.set(xlim=(-.2,3.5),ylim=(-.2,4),xlabel='x',ylabel='y',title='LP: max 3x+2y'); ax.legend(); fig.tight_layout(); fig.savefig(target/'lp_feasible.png',dpi=160); plt.close(fig)
    X=np.column_stack([np.arange(-2,3),np.ones(5)]); y=2*X[:,0]+1
    r=gradient_descent(regression_loss(X,y),[0,0],step=.3,tol=1e-7)
    print('8. ML regression:',r.x,'converged:',r.converged)
    fig,ax=plt.subplots(figsize=(6,4)); ax.semilogy(np.maximum(r.losses,1e-16)); ax.set(xlabel='Iteration',ylabel='MSE / 2',title='Linear regression training'); fig.tight_layout(); fig.savefig(target/'ml_loss.png',dpi=160); plt.close(fig)

if __name__=='__main__':
    main()
