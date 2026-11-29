# -*- coding: utf-8 -*-
"""
Created on Sun Mar  8 16:20:37 2026
@author: derek
"""
import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 15})
osgen, pc, pcunc, vs, vsunc= np.loadtxt('PE_s2.csv', skiprows = 1, unpack=True, delimiter=",")
inten=osgen*0.072
def modfun1(x, a, b):
    return a*x+b
def modfun2(x, a):
    return np.ones(len(x))*a
osgen = osgen[2:]
inten = inten[2:]
pc = pc[2:]
pcunc = pcunc[2:]
vs = vs[2:]
vsunc = vsunc[2:]
popt1, pcov1 = curve_fit(modfun1, inten, pc, absolute_sigma=True, sigma=pcunc)
pstd1 = np.sqrt(np.diag(pcov1))
print(popt1, pstd1)
res1 = pc-modfun1(inten, popt1[0], popt1[1])
chisr1 = np.sum((res1/pcunc)**2)/(len(inten)-1)
print(chisr1)
fig, (ax1, ax2) = plt.subplots(2)
ax1.errorbar(inten,pc,yerr=pcunc,label = 'data', fmt='o')
ax1.plot(inten,modfun1(inten, popt1[0], popt1[1]),label='model')
ax1.set_ylabel('Photocurrent (V)')
ax1.set_xlabel('Intensity (W/m^2)')
ax1.set_title('Photocurrent vs Intensity')
ax1.legend(fontsize=14)
ax1.ticklabel_format(style='plain', axis='y', useOffset=False)  # ← fixed
ax2.errorbar(inten,res1,yerr=pcunc, fmt='o')
ax2.hlines(0, 0, inten[len(inten)-1], colors="red")
ax2.set_ylabel('Residuals')
ax2.set_xlabel('Intensity (W/m^2)')
ax2.set_title('Residuals')
ax2.ticklabel_format(style='plain', axis='y', useOffset=False)  # ← fixed
plt.subplots_adjust(left=0.17, hspace=0.3, top=0.96, bottom=0.08)
popt2, pcov2 = curve_fit(modfun2, inten, vs, absolute_sigma=True, sigma=vsunc)
pstd2 = np.sqrt(np.diag(pcov2))
print(popt2, pstd2)
res2 = vs-modfun2(inten, popt2[0])
chisr2 = np.sum((res2/vsunc)**2)/(len(inten)-1)
print(chisr2)
fig2, (ax3, ax4) = plt.subplots(2)
ax3.errorbar(inten,vs,yerr=vsunc,label = 'data', fmt='o')
ax3.plot(inten,modfun2(inten, popt2[0]),label='model')
ax3.set_ylabel('Stopping Voltage (V)')
ax3.set_xlabel('Intensity (W/m^2)')
ax3.set_title('Stopping Voltage vs Intensity')
ax3.legend(fontsize=14, loc='lower right')
ax3.ticklabel_format(style='plain', axis='y', useOffset=False)  # ← fixed
ax4.errorbar(inten,res2,yerr=vsunc, fmt='o')
ax4.hlines(0, 0.1, inten[len(inten)-1], colors="red")
ax4.set_ylabel('Residuals')
ax4.set_xlabel('Intensity (W/m^2)')
ax4.set_title('Residuals')
ax4.ticklabel_format(style='plain', axis='y', useOffset=False)  # ← fixed
plt.subplots_adjust(left=0.17, hspace=0.3, top=0.96, bottom=0.08)
plt.show()
