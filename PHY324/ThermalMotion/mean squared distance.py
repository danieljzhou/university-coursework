"""
Created on Wed Mar 25 16:47:38 2026

@author: derek
"""
import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 20})

t1, x1 = np.loadtxt('Trial1_results.csv', comments=None, delimiter=",", skiprows = 1, usecols=(1, 5), unpack=True, max_rows=120)
t2, x2 = np.loadtxt('Trial2_results.csv', comments=None, delimiter=",", skiprows = 1, usecols=(1, 5), unpack=True, max_rows=120)
t3, x3 = np.loadtxt('Trial3_results.csv', comments=None, delimiter=",", skiprows = 1, usecols=(1, 5), unpack=True, max_rows=120)
t4, x4 = np.loadtxt('Trial4_results.csv', comments=None, delimiter=",", skiprows = 1, usecols=(1, 5), unpack=True, max_rows=120)
t5, x5 = np.loadtxt('Trial5_results.csv', comments=None, delimiter=",", skiprows = 1, usecols=(1, 5), unpack=True, max_rows=120)
t6, x6 = np.loadtxt('Trial6_results.csv', comments=None, delimiter=",", skiprows = 1, usecols=(1, 5), unpack=True, max_rows=120)
t7, x7 = np.loadtxt('Trial7_results.csv', comments=None, delimiter=",", skiprows = 1, usecols=(1, 5), unpack=True, max_rows=120)
t8, x8 = np.loadtxt('Trial8_results.csv', comments=None, delimiter=",", skiprows = 1, usecols=(1, 5), unpack=True, max_rows=120)
t9, x9 = np.loadtxt('Trial9_results.csv', comments=None, delimiter=",", skiprows = 1, usecols=(1, 5), unpack=True, max_rows=120)
t10, x10 = np.loadtxt('Trial10_results.csv', comments=None, delimiter=",", skiprows = 1, usecols=(1, 5), unpack=True, max_rows=120)

tunc = np.ones(len(t1))*0.03
dist1=[0]
dist2=[0]
dist3=[0]
dist4=[0]
dist5=[0]
dist6=[0]
dist7=[0]
dist8=[0]
dist9=[0]
dist10=[0]
dist=[0]
u=[0.2]
for i in range(1, len(x1)):
    dist1.append(((x1[i]-x1[0])*0.1204)**2)
    dist2.append(((x2[i]-x2[0])*0.1204)**2)
    dist3.append(((x3[i]-x3[0])*0.1204)**2)
    dist4.append(((x4[i]-x4[0])*0.1204)**2)
    dist5.append(((x5[i]-x5[0])*0.1204)**2)
    dist6.append(((x6[i]-x6[0])*0.1204)**2)
    dist7.append(((x7[i]-x7[0])*0.1204)**2)
    dist8.append(((x8[i]-x8[0])*0.1204)**2)
    dist9.append(((x9[i]-x9[0])*0.1204)**2)
    dist10.append(((x10[i]-x10[0])*0.1204)**2)
    dist.append(np.mean([dist1[i], dist2[i], dist3[i], dist4[i], dist5[i], dist6[i], dist7[i], dist8[i], dist9[i], dist10[i]]))
    u.append(((dist[i]-dist[i-1])**2*0.003**2 + 0.2**2)**(1/2))
d=np.array(dist)
xunc = np.array(u)

def modfun(x, a):
    return a*x

popt, pcov = curve_fit(modfun, t1, d, absolute_sigma=True, sigma=xunc)
pstd = np.sqrt(np.diag(pcov))
print(popt, pstd)

res = d-modfun(t1, popt[0])
chisr = np.sum((res/np.sqrt(xunc**2+(popt[0]*tunc)**2))**2)/(len(t1)-1)
print(chisr)

D=popt[0]/2
k=D*10**-12*6*np.pi*(0.94*10**-3)*(0.95*10**-6)/296.5
kunc=np.sqrt((pstd[0]*10**-12*6*np.pi*(0.94*10**-3)*(0.95*10**-6)/296.5)**2 +
             (0.05*D*10**-12*6*np.pi*(10**-3)*(0.95*10**-6)/296.5)**2+
             (0.1*D*10**-12*6*np.pi*(0.94*10**-3)*10**-6/296.5)**2+
             (0.5*D*10**-12*6*np.pi*(0.94*10**-3)*(0.95*10**-6)/296.5**2)**2)

print(k, kunc)

plt.errorbar(t1,d,xerr=tunc,yerr=xunc,label = 'data', fmt='o')
plt.plot(t1,modfun(t1, popt[0]),label='model',color='r')
plt.ylabel('Distance Squared ($\mu$m$^2$)')
plt.xlabel('Time (s)')
plt.title('Mean Squared Distance vs Time')
plt.legend(fontsize=14)
plt.show()

plt.errorbar(t1,res,xerr=tunc, yerr=xunc, fmt='o')
plt.hlines(0, 0, t1[len(t1)-1], colors="red")
plt.ylabel('Residuals')
plt.xlabel('Time (s)')
plt.title('Residuals')
plt.show()
