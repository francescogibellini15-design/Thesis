from sympy import *
init_printing(use_latex=True)
from scipy.integrate import solve_ivp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnchoredText
from matplotlib.patches import Circle


#SYMBOLIC EXPRESSION

t,r,theta,phi = symbols('t r theta phi', cls = Function)
td,rd,thetad,phid = symbols('td rd thetad phid', cls = Function)
lam = symbols('lam')
m = symbols('m', positive = True)

t = t(lam)
r = r(lam)
theta = theta(lam)
phi = phi(lam)

td = td(lam)
rd = rd(lam)
thetad = thetad(lam)
phid = phid(lam)

tdd = -(m/(r*(r - 2*m)) * td * rd)
rdd = -(m*(r-2*m)/r**3*td**2 - m/(r*(r-2*m))*rd**2 - 
          (r-2*m)*thetad**2 - (r-2*m)*sin(theta)**2*phid**2)
thetadd = -(2/r*thetad*rd - sin(2*theta)/2*phid**2)
phidd =  -(2/r*rd*phid + 2*cot(theta)*thetad*phid)


#DEFINING THE METRIC
m_val = 1

metric_t = -(1-2*m/r)
metric_r = 1/(1-2*m/r)
metric_theta = r**2
metric_phi = r**2*sin(theta)**2

metric = np.array([metric_t, metric_r, 
          metric_theta, metric_phi])


#TRANSLATING SYMBOLIC TO NUMERICAL
dd_m_sub = [e.subs(m,m_val) for e in [tdd,rdd,thetadd,phidd]]
g_m_sub = [e.subs(m,m_val) for e in metric]

f_dd = lambdify(
    (t,r,theta,phi,td,rd,thetad,phid),
    dd_m_sub,
    'numpy'
)

metric_lam = lambdify((r, theta), g_m_sub, 'numpy')

def null_curve(r_,th_, ders):
    g = np.array(metric_lam(r_,th_))
    v = np.array(ders)
    dt = np.sqrt(-(np.sum(g[1:]*v**2)/g[0]))
    return dt

def geod(lam,coord):
    [t,r,theta,phi] = coord[:4]
    v = coord[4:]
    return [ *v, *f_dd(*coord)]

def horizon(lam, y):
    return y[1] - 2*m_val*1.001

def cart_conv(sph_coord):

    t_a = sph_coord[0]
    r_a  = sph_coord[1]
    phi_a = sph_coord[2]
    th_a = sph_coord[3]

    z_a = r_a * np.sin(th_a) * np.cos(phi_a) 
    x_a = r_a * np.sin(th_a) * np.sin(phi_a)
    
    y_a = r_a * -np.cos(th_a)
    
    return [x_a,y_a,z_a,t_a]

def solve_geod(t0,r0,theta0,phi0,rd0,thetad0,phid0, reverse = 1, lam_max = 2000, n_lam = 1000):

    td0 = null_curve(r0, theta0, [rd0,thetad0,phid0])
    coord0 = [t0,r0,theta0,phi0,td0,rd0,thetad0,phid0]

    lam0 = 0
    lam_space=np.linspace(lam0,reverse*lam_max,n_lam)

    horizon.terminal = True

    sol = solve_ivp(
        geod,
        [lam_space[0], lam_space[-1] ],
        coord0,
        method='DOP853', #method to 8th order
        rtol=1e-10, atol=1e-12, #smaller tolerance for best accuracy
        t_eval = lam_space,
        events = horizon
    )

    t_a,r_a,th_a,phi_a,td_a,rd_a,thd_a,phid_a = sol.y

    
    return [t_a,r_a,th_a,phi_a]


geo_vec = np.vectorize(solve_geod, otypes=[object])

def solve_geod_b(t0,r0,theta0,phi0, b, E = 1, reverse = 1, lam_max = 2000, n_lam = 1000):
    
    f = (1-2*m_val/r0)
    
    td0 = E/f
    rd0 = -E*np.sqrt(1-f*b**2/r0**2)
    phid0 = b*E/(r0**2 * np.sin(theta0)**2)
    thetad0 = 0.0
    
    coord0 = np.asarray([t0,r0,theta0,phi0,td0,rd0,thetad0,phid0], dtype=float)

    lam0 = 0
    lam_space=np.linspace(lam0,reverse*lam_max,n_lam)

    horizon.terminal = True

    sol = solve_ivp(
        geod,
        [lam_space[0], lam_space[-1]],
        coord0,
        method='DOP853', #method to 8th order
        rtol=1e-10, atol=1e-12, #smaller tolerance for best accuracy
        first_step=1000, #initial step size
        t_eval = lam_space,
        events = horizon
    )

    t_a,r_a,th_a,phi_a,td_a,rd_a,thd_a,phid_a = sol.y

    
    return [t_a,r_a,phi_a,th_a]

#Finding intersection with source
def intersect(geod, r_source, phi_source = np.pi/2, dir = 1):
    r = geod[1]
    phi = geod[2]

#    if dir>0:
#        idx = np.flatnonzero((r>r_source) & (phi>phi_source))[0]
#    else:
#        idx = np.flatnonzero((r>r_source) & (phi<phi_source))[0]

    idx = np.flatnonzero( (r>r_source) & ((phi>np.pi/2) | (phi<-np.pi/2) ) )[0]

    return idx

#Computing winding numbers in both polar and azimuthal
def winding_nums(geod):
    phi = np.unwrap(geod[2])
    th = np.unwrap(geod[3])

    deltaphi = phi[-1] - phi[0]
    deltath = th[-1] - th[0]

    return np.abs(deltaphi)/(2*np.pi),np.abs(deltath)/(2*np.pi)


#TIME DELAY SURFACE
def time_delay_sym(geod, r_source, b):
    
    dir = 1

    if b<0:
        dir = -1

    idx = intersect(geod, r_source)


    geod = [component[:idx + 1] for component in geod]

    b = np.abs(b)
    
    r = geod[1]
    phi = geod[2]
    th = geod[3]
    
    R = 1 - b**2/r**2 * (1 - 2*m_val/r)

    turn = np.argmin(r)
    
    integrand_phi = b/r**2*1/np.sqrt(R)
    integrand_T = 1/((1-2*m_val/r)*np.sqrt(R))

    integrand = integrand_T - b*integrand_phi    

    sweep_a = np.trapezoid(integrand[:turn-1], x = r[:turn-1])
    sweep_b = np.trapezoid(integrand[turn+2:], x = r[turn+2:])

    x0 = r[0] * np.sin(th[0]) * np.sin(phi[0])
    y0 = - np.cos(th[0])


    rho = np.arctan2(y0,x0)

    offset = np.pi/36

    return sweep_b - sweep_a + b*np.pi #- x0*offset

def asymmetry(b,rho,offset):

    return b*np.cos(rho)*offset


#Plotting
def plotter_3d(geos, m_val):
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')

    u,v = np.mgrid[0:2*np.pi:60j, 0:np.pi:30j]
    R = 2*m_val
    ax.plot_surface(
        R*np.cos(u)*np.sin(v),
        R*np.sin(u)*np.sin(v),
        R*np.cos(v),
        color = 'grey'
    )

    for j in geos:
        change_idx = np.where(j[2][:-1] * j[2][1:] < 0)[0]
        if  len(change_idx)>2:
            ax.plot(j[0],j[2],j[1], color = 'red') #photon ring
        else:
            if len(change_idx) == 2:
               ax.plot(j[0],j[2],j[1], color = 'orange') #lensing ring
            else:  
                ax.plot(j[0],j[2],j[1], color = 'lightblue') #direct

    """
    for j in geos:
        b = np.linalg.norm([j[0][0],j[1][0]])
        if  5.19*m_val < b  and b < 5.23*m_val:
            ax.plot(j[1],j[2],j[0], color = 'red')
        else:
            if 5.02*m_val < b  and b < 6.17*m_val:
                ax.plot(j[1],j[2],j[0], color = 'orange')
            else:
                if b <= 5.02*m_val:
                    ax.plot(j[1],j[2],j[0], color = 'lightgreen')
                else:  ax.plot(j[1],j[2],j[0], color = 'lightblue')
    """

    ax.set_xlim(-30,30)
    ax.set_ylim(-30,30)
    ax.set_zlim(-30,30)

    ax.set_box_aspect((1,1,1))

    ax.set_xlabel('x')
    ax.set_ylabel('z')
    ax.set_zlabel('y')

    return



def plotter_2d(geos, m_val, xlim = [-50,50], ylim = [-50,50]):
    fig = plt.figure()
    ax = fig.add_subplot()

    for i in geos:
        ax.plot(i[2],i[0])

    R = 2*m_val
    ax.add_patch(Circle((0,0),R,color='black'))

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect('equal')



    ax.set_xlabel('x')
    ax.set_ylabel('y')

    return

def td_plot(Td,b_space,rho_space,levels = 20, linewidths = 0.2, m_val = 1, r_source = 10, plot_bc = True):
    #CREATING SCREEN GRID
    rs = 2*m_val

    bc = 3*np.sqrt(3)*m_val   
    bmax = np.sqrt(r_source**3/(r_source-2*m_val)) 

    R,RHO = np.meshgrid(b_space,rho_space)

    Y = R*np.sin(RHO)
    X = R*np.cos(RHO)

    #Plotting
    fig,ax = plt.subplots()
    ax.set_aspect('equal')
    surface = ax.contourf(X, Y, TD.tolist(), levels = levels)
    ax.contour(X, Y, TD.tolist(), levels = levels, colors = "black", linewidths = linewidths)
    ax.add_patch(Circle((0,0), radius = rs, color = "black"))

    if plot_bc:
        ax.add_patch(Circle((0,0), radius = bc, fill = False, color = "red"))
    
    fig.colorbar(surface, ax=ax, label="Time delay")

    

#RUNGE KUTTA 4TH ORDER METHOD
rs = 2*m_val
cdtau = 1e-2 # Courant Number


def derivatives(x, v):
    """ derivatives found using geodesic equation """

    # dx/dtau = v by definition
    dxdtau = v.copy()

    # shorthands
    r   =x[1]
    vt  =v[0]
    vr  =v[1]
    vphi=v[2]

    # derivatives using geodesic equation and Christoffel symbols from Catalogue of Spacetimes (Müller & Grave, 2010)
    dvtdtau   = -rs / (r*(r-rs)) * vt*vr
    dvrdtau   = -rs*(r-rs)/(2*r**3) * vt**2 + rs/(2*r*(r-rs)) * vr**2 + (r-rs) * vphi**2
    dvphidtau = -2/r * vr*vphi

    return dxdtau, np.array([dvtdtau, dvrdtau, dvphidtau])


def RK_step(x, v):
    
    x0 = x.copy()
    v0 = v.copy()

    xk1, vk1 = derivatives(x0, v0)

    vsquared = np.sum(np.abs(xk1**2 * np.array([-(1-rs/x0[1]), 1/(1-rs/x0[1]), x0[1]**2])))
    asquared = np.sum(np.abs(vk1**2 * np.array([-(1-rs/x0[1]), 1/(1-rs/x0[1]), x0[1]**2])))

    dtau = cdtau * (vsquared/asquared)**0.5
   
    xk2, vk2 = derivatives(x0 + xk1*dtau/2, v0 + vk1*dtau/2)
    xk3, vk3 = derivatives(x0 + xk2*dtau/2, v0 + vk2*dtau/2)
    xk4, vk4 = derivatives(x0 + xk3*dtau, v0 + vk3*dtau)

    xnew = x0 + dtau/6 * (xk1 + 2*xk2 + 2*xk3 + xk4)
    vnew = v0 + dtau/6 * (vk1 + 2*vk2 + 2*vk3 + vk4)

    return xnew, vnew, dtau

def initial_conditions(t0=0, r0=10*rs, phi0 = 0., E = 1., b=5, neg_vr0 = False):
    
    L = b*E
    
    x0 = np.array([t0,r0,phi0])
    
    # From conserved quantities (Energy E and Angular Momentum L), b = impact parameter = L/E
    vt0 = E / (1 - rs/r0)
    vphi0 = L / r0**2 
   
    # normalization requires |v|^2 = -1
    vr0 = np.sqrt(
        (1-rs/r0)**2 * vt0**2 - (1-rs/r0) * r0**2 * vphi0**2 - (1-rs/r0)
    )

    if neg_vr0:
        vr0 *= -1

    v0 = np.array([vt0, vr0, vphi0])
    return x0, v0

def solve_geod_RK(r0, phi0, E, b, neg_vr0=True, nsteps=100):
    x, v = initial_conditions(r0=r0, phi0 = phi0 , E=E, b = b, neg_vr0=neg_vr0)

    rs = 2*m_val
    cdtau = 1e-2 # Courant Number

    x_arr = [x]
    v_arr = [v]
    tau_arr = [0.]

    for i in range(nsteps):
        x, v, dtau = RK_step(x, v)
        if x[1] < rs or tau_arr[-1]+dtau>2e9:
            # we stop if the photon reaches the Schwarzschild Radius
            break
        x_arr.append(x)
        v_arr.append(v)
        tau_arr.append(tau_arr[-1]+dtau)

    x_arr = np.array(x_arr).T
    x_arr = np.append(x_arr, np.full((1, len(x_arr[0])), np.pi/2), axis=0)


    return x_arr
