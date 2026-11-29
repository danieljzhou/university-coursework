"""
ALARM — A Logical Alarm Reduction Mechanism

A Bayesian network for patient monitoring during anesthesia.
37 variables, 46 directed edges.

Originally developed by Beinlich, Suermondt, Chavez & Cooper (1989)
for the Second European Conference on AI in Medicine.
CPTs from the bnlearn repository (www.bnlearn.com/bnrepository).

This is the most widely used benchmark network in the Bayesian
network literature, cited in thousands of papers.

Network structure:
  Root causes (12): conditions/equipment states not directly observed
  Intermediate (13): internal physiological variables
  Observable (12): sensor readings and clinical observations
"""

from bnetbase import *

# ── Variables ─────────────────────────────────────────────────────

history = Variable('HISTORY', ['TRUE', 'FALSE'])
cvp = Variable('CVP', ['LOW', 'NORMAL', 'HIGH'])
pcwp = Variable('PCWP', ['LOW', 'NORMAL', 'HIGH'])
hypovolemia = Variable('HYPOVOLEMIA', ['TRUE', 'FALSE'])
lvedvolume = Variable('LVEDVOLUME', ['LOW', 'NORMAL', 'HIGH'])
lvfailure = Variable('LVFAILURE', ['TRUE', 'FALSE'])
strokevolume = Variable('STROKEVOLUME', ['LOW', 'NORMAL', 'HIGH'])
errlowoutput = Variable('ERRLOWOUTPUT', ['TRUE', 'FALSE'])
hrbp = Variable('HRBP', ['LOW', 'NORMAL', 'HIGH'])
hrekg = Variable('HREKG', ['LOW', 'NORMAL', 'HIGH'])
errcauter = Variable('ERRCAUTER', ['TRUE', 'FALSE'])
hrsat = Variable('HRSAT', ['LOW', 'NORMAL', 'HIGH'])
insuffanesth = Variable('INSUFFANESTH', ['TRUE', 'FALSE'])
anaphylaxis = Variable('ANAPHYLAXIS', ['TRUE', 'FALSE'])
tpr = Variable('TPR', ['LOW', 'NORMAL', 'HIGH'])
expco2 = Variable('EXPCO2', ['ZERO', 'LOW', 'NORMAL', 'HIGH'])
kinkedtube = Variable('KINKEDTUBE', ['TRUE', 'FALSE'])
minvol = Variable('MINVOL', ['ZERO', 'LOW', 'NORMAL', 'HIGH'])
fio2 = Variable('FIO2', ['LOW', 'NORMAL'])
pvsat = Variable('PVSAT', ['LOW', 'NORMAL', 'HIGH'])
sao2 = Variable('SAO2', ['LOW', 'NORMAL', 'HIGH'])
pap = Variable('PAP', ['LOW', 'NORMAL', 'HIGH'])
pulmembolus = Variable('PULMEMBOLUS', ['TRUE', 'FALSE'])
shunt = Variable('SHUNT', ['NORMAL', 'HIGH'])
intubation = Variable('INTUBATION', ['NORMAL', 'ESOPHAGEAL', 'ONESIDED'])
press = Variable('PRESS', ['ZERO', 'LOW', 'NORMAL', 'HIGH'])
disconnect = Variable('DISCONNECT', ['TRUE', 'FALSE'])
minvolset = Variable('MINVOLSET', ['LOW', 'NORMAL', 'HIGH'])
ventmach = Variable('VENTMACH', ['ZERO', 'LOW', 'NORMAL', 'HIGH'])
venttube = Variable('VENTTUBE', ['ZERO', 'LOW', 'NORMAL', 'HIGH'])
ventlung = Variable('VENTLUNG', ['ZERO', 'LOW', 'NORMAL', 'HIGH'])
ventalv = Variable('VENTALV', ['ZERO', 'LOW', 'NORMAL', 'HIGH'])
artco2 = Variable('ARTCO2', ['LOW', 'NORMAL', 'HIGH'])
catechol = Variable('CATECHOL', ['NORMAL', 'HIGH'])
hr = Variable('HR', ['LOW', 'NORMAL', 'HIGH'])
co = Variable('CO', ['LOW', 'NORMAL', 'HIGH'])
bp = Variable('BP', ['LOW', 'NORMAL', 'HIGH'])

# ── Factors (Conditional Probability Tables) ───────────────────────

F1 = Factor("P(HISTORY|LVFAILURE)", [history, lvfailure])
F1.add_values([
    ['TRUE', 'TRUE', 0.9],
    ['FALSE', 'TRUE', 0.1],
    ['TRUE', 'FALSE', 0.01],
    ['FALSE', 'FALSE', 0.99],
])

F2 = Factor("P(CVP|LVEDVOLUME)", [cvp, lvedvolume])
F2.add_values([
    ['LOW', 'LOW', 0.95],
    ['NORMAL', 'LOW', 0.04],
    ['HIGH', 'LOW', 0.01],
    ['LOW', 'NORMAL', 0.04],
    ['NORMAL', 'NORMAL', 0.95],
    ['HIGH', 'NORMAL', 0.01],
    ['LOW', 'HIGH', 0.01],
    ['NORMAL', 'HIGH', 0.29],
    ['HIGH', 'HIGH', 0.7],
])

F3 = Factor("P(PCWP|LVEDVOLUME)", [pcwp, lvedvolume])
F3.add_values([
    ['LOW', 'LOW', 0.95],
    ['NORMAL', 'LOW', 0.04],
    ['HIGH', 'LOW', 0.01],
    ['LOW', 'NORMAL', 0.04],
    ['NORMAL', 'NORMAL', 0.95],
    ['HIGH', 'NORMAL', 0.01],
    ['LOW', 'HIGH', 0.01],
    ['NORMAL', 'HIGH', 0.04],
    ['HIGH', 'HIGH', 0.95],
])

F4 = Factor("P(HYPOVOLEMIA)", [hypovolemia])
F4.add_values([
    ['TRUE', 0.2],
    ['FALSE', 0.8],
])

F5 = Factor("P(LVEDVOLUME|HYPOVOLEMIA, LVFAILURE)", [lvedvolume, hypovolemia, lvfailure])
F5.add_values([
    ['LOW', 'TRUE', 'TRUE', 0.95],
    ['NORMAL', 'TRUE', 'TRUE', 0.04],
    ['HIGH', 'TRUE', 'TRUE', 0.01],
    ['LOW', 'FALSE', 'TRUE', 0.98],
    ['NORMAL', 'FALSE', 'TRUE', 0.01],
    ['HIGH', 'FALSE', 'TRUE', 0.01],
    ['LOW', 'TRUE', 'FALSE', 0.01],
    ['NORMAL', 'TRUE', 'FALSE', 0.09],
    ['HIGH', 'TRUE', 'FALSE', 0.9],
    ['LOW', 'FALSE', 'FALSE', 0.05],
    ['NORMAL', 'FALSE', 'FALSE', 0.9],
    ['HIGH', 'FALSE', 'FALSE', 0.05],
])

F6 = Factor("P(LVFAILURE)", [lvfailure])
F6.add_values([
    ['TRUE', 0.05],
    ['FALSE', 0.95],
])

F7 = Factor("P(STROKEVOLUME|HYPOVOLEMIA, LVFAILURE)", [strokevolume, hypovolemia, lvfailure])
F7.add_values([
    ['LOW', 'TRUE', 'TRUE', 0.98],
    ['NORMAL', 'TRUE', 'TRUE', 0.01],
    ['HIGH', 'TRUE', 'TRUE', 0.01],
    ['LOW', 'FALSE', 'TRUE', 0.95],
    ['NORMAL', 'FALSE', 'TRUE', 0.04],
    ['HIGH', 'FALSE', 'TRUE', 0.01],
    ['LOW', 'TRUE', 'FALSE', 0.5],
    ['NORMAL', 'TRUE', 'FALSE', 0.49],
    ['HIGH', 'TRUE', 'FALSE', 0.01],
    ['LOW', 'FALSE', 'FALSE', 0.05],
    ['NORMAL', 'FALSE', 'FALSE', 0.9],
    ['HIGH', 'FALSE', 'FALSE', 0.05],
])

F8 = Factor("P(ERRLOWOUTPUT)", [errlowoutput])
F8.add_values([
    ['TRUE', 0.05],
    ['FALSE', 0.95],
])

F9 = Factor("P(HRBP|ERRLOWOUTPUT, HR)", [hrbp, errlowoutput, hr])
F9.add_values([
    ['LOW', 'TRUE', 'LOW', 0.98],
    ['NORMAL', 'TRUE', 'LOW', 0.01],
    ['HIGH', 'TRUE', 'LOW', 0.01],
    ['LOW', 'FALSE', 'LOW', 0.4],
    ['NORMAL', 'FALSE', 'LOW', 0.59],
    ['HIGH', 'FALSE', 'LOW', 0.01],
    ['LOW', 'TRUE', 'NORMAL', 0.3],
    ['NORMAL', 'TRUE', 'NORMAL', 0.4],
    ['HIGH', 'TRUE', 'NORMAL', 0.3],
    ['LOW', 'FALSE', 'NORMAL', 0.98],
    ['NORMAL', 'FALSE', 'NORMAL', 0.01],
    ['HIGH', 'FALSE', 'NORMAL', 0.01],
    ['LOW', 'TRUE', 'HIGH', 0.01],
    ['NORMAL', 'TRUE', 'HIGH', 0.98],
    ['HIGH', 'TRUE', 'HIGH', 0.01],
    ['LOW', 'FALSE', 'HIGH', 0.01],
    ['NORMAL', 'FALSE', 'HIGH', 0.01],
    ['HIGH', 'FALSE', 'HIGH', 0.98],
])

F10 = Factor("P(HREKG|ERRCAUTER, HR)", [hrekg, errcauter, hr])
F10.add_values([
    ['LOW', 'TRUE', 'LOW', 0.3333333],
    ['NORMAL', 'TRUE', 'LOW', 0.3333333],
    ['HIGH', 'TRUE', 'LOW', 0.3333333],
    ['LOW', 'FALSE', 'LOW', 0.3333333],
    ['NORMAL', 'FALSE', 'LOW', 0.3333333],
    ['HIGH', 'FALSE', 'LOW', 0.3333333],
    ['LOW', 'TRUE', 'NORMAL', 0.3333333],
    ['NORMAL', 'TRUE', 'NORMAL', 0.3333333],
    ['HIGH', 'TRUE', 'NORMAL', 0.3333333],
    ['LOW', 'FALSE', 'NORMAL', 0.98],
    ['NORMAL', 'FALSE', 'NORMAL', 0.01],
    ['HIGH', 'FALSE', 'NORMAL', 0.01],
    ['LOW', 'TRUE', 'HIGH', 0.01],
    ['NORMAL', 'TRUE', 'HIGH', 0.98],
    ['HIGH', 'TRUE', 'HIGH', 0.01],
    ['LOW', 'FALSE', 'HIGH', 0.01],
    ['NORMAL', 'FALSE', 'HIGH', 0.01],
    ['HIGH', 'FALSE', 'HIGH', 0.98],
])

F11 = Factor("P(ERRCAUTER)", [errcauter])
F11.add_values([
    ['TRUE', 0.1],
    ['FALSE', 0.9],
])

F12 = Factor("P(HRSAT|ERRCAUTER, HR)", [hrsat, errcauter, hr])
F12.add_values([
    ['LOW', 'TRUE', 'LOW', 0.3333333],
    ['NORMAL', 'TRUE', 'LOW', 0.3333333],
    ['HIGH', 'TRUE', 'LOW', 0.3333333],
    ['LOW', 'FALSE', 'LOW', 0.3333333],
    ['NORMAL', 'FALSE', 'LOW', 0.3333333],
    ['HIGH', 'FALSE', 'LOW', 0.3333333],
    ['LOW', 'TRUE', 'NORMAL', 0.3333333],
    ['NORMAL', 'TRUE', 'NORMAL', 0.3333333],
    ['HIGH', 'TRUE', 'NORMAL', 0.3333333],
    ['LOW', 'FALSE', 'NORMAL', 0.98],
    ['NORMAL', 'FALSE', 'NORMAL', 0.01],
    ['HIGH', 'FALSE', 'NORMAL', 0.01],
    ['LOW', 'TRUE', 'HIGH', 0.01],
    ['NORMAL', 'TRUE', 'HIGH', 0.98],
    ['HIGH', 'TRUE', 'HIGH', 0.01],
    ['LOW', 'FALSE', 'HIGH', 0.01],
    ['NORMAL', 'FALSE', 'HIGH', 0.01],
    ['HIGH', 'FALSE', 'HIGH', 0.98],
])

F13 = Factor("P(INSUFFANESTH)", [insuffanesth])
F13.add_values([
    ['TRUE', 0.1],
    ['FALSE', 0.9],
])

F14 = Factor("P(ANAPHYLAXIS)", [anaphylaxis])
F14.add_values([
    ['TRUE', 0.01],
    ['FALSE', 0.99],
])

F15 = Factor("P(TPR|ANAPHYLAXIS)", [tpr, anaphylaxis])
F15.add_values([
    ['LOW', 'TRUE', 0.98],
    ['NORMAL', 'TRUE', 0.01],
    ['HIGH', 'TRUE', 0.01],
    ['LOW', 'FALSE', 0.3],
    ['NORMAL', 'FALSE', 0.4],
    ['HIGH', 'FALSE', 0.3],
])

F16 = Factor("P(EXPCO2|ARTCO2, VENTLUNG)", [expco2, artco2, ventlung])
F16.add_values([
    ['ZERO', 'LOW', 'ZERO', 0.97],
    ['LOW', 'LOW', 'ZERO', 0.01],
    ['NORMAL', 'LOW', 'ZERO', 0.01],
    ['HIGH', 'LOW', 'ZERO', 0.01],
    ['ZERO', 'NORMAL', 'ZERO', 0.01],
    ['LOW', 'NORMAL', 'ZERO', 0.97],
    ['NORMAL', 'NORMAL', 'ZERO', 0.01],
    ['HIGH', 'NORMAL', 'ZERO', 0.01],
    ['ZERO', 'HIGH', 'ZERO', 0.01],
    ['LOW', 'HIGH', 'ZERO', 0.97],
    ['NORMAL', 'HIGH', 'ZERO', 0.01],
    ['HIGH', 'HIGH', 'ZERO', 0.01],
    ['ZERO', 'LOW', 'LOW', 0.01],
    ['LOW', 'LOW', 'LOW', 0.97],
    ['NORMAL', 'LOW', 'LOW', 0.01],
    ['HIGH', 'LOW', 'LOW', 0.01],
    ['ZERO', 'NORMAL', 'LOW', 0.97],
    ['LOW', 'NORMAL', 'LOW', 0.01],
    ['NORMAL', 'NORMAL', 'LOW', 0.01],
    ['HIGH', 'NORMAL', 'LOW', 0.01],
    ['ZERO', 'HIGH', 'LOW', 0.01],
    ['LOW', 'HIGH', 'LOW', 0.01],
    ['NORMAL', 'HIGH', 'LOW', 0.97],
    ['HIGH', 'HIGH', 'LOW', 0.01],
    ['ZERO', 'LOW', 'NORMAL', 0.01],
    ['LOW', 'LOW', 'NORMAL', 0.01],
    ['NORMAL', 'LOW', 'NORMAL', 0.97],
    ['HIGH', 'LOW', 'NORMAL', 0.01],
    ['ZERO', 'NORMAL', 'NORMAL', 0.01],
    ['LOW', 'NORMAL', 'NORMAL', 0.01],
    ['NORMAL', 'NORMAL', 'NORMAL', 0.97],
    ['HIGH', 'NORMAL', 'NORMAL', 0.01],
    ['ZERO', 'HIGH', 'NORMAL', 0.97],
    ['LOW', 'HIGH', 'NORMAL', 0.01],
    ['NORMAL', 'HIGH', 'NORMAL', 0.01],
    ['HIGH', 'HIGH', 'NORMAL', 0.01],
    ['ZERO', 'LOW', 'HIGH', 0.01],
    ['LOW', 'LOW', 'HIGH', 0.01],
    ['NORMAL', 'LOW', 'HIGH', 0.01],
    ['HIGH', 'LOW', 'HIGH', 0.97],
    ['ZERO', 'NORMAL', 'HIGH', 0.01],
    ['LOW', 'NORMAL', 'HIGH', 0.01],
    ['NORMAL', 'NORMAL', 'HIGH', 0.01],
    ['HIGH', 'NORMAL', 'HIGH', 0.97],
    ['ZERO', 'HIGH', 'HIGH', 0.01],
    ['LOW', 'HIGH', 'HIGH', 0.01],
    ['NORMAL', 'HIGH', 'HIGH', 0.01],
    ['HIGH', 'HIGH', 'HIGH', 0.97],
])

F17 = Factor("P(KINKEDTUBE)", [kinkedtube])
F17.add_values([
    ['TRUE', 0.04],
    ['FALSE', 0.96],
])

F18 = Factor("P(MINVOL|INTUBATION, VENTLUNG)", [minvol, intubation, ventlung])
F18.add_values([
    ['ZERO', 'NORMAL', 'ZERO', 0.97],
    ['LOW', 'NORMAL', 'ZERO', 0.01],
    ['NORMAL', 'NORMAL', 'ZERO', 0.01],
    ['HIGH', 'NORMAL', 'ZERO', 0.01],
    ['ZERO', 'ESOPHAGEAL', 'ZERO', 0.01],
    ['LOW', 'ESOPHAGEAL', 'ZERO', 0.97],
    ['NORMAL', 'ESOPHAGEAL', 'ZERO', 0.01],
    ['HIGH', 'ESOPHAGEAL', 'ZERO', 0.01],
    ['ZERO', 'ONESIDED', 'ZERO', 0.01],
    ['LOW', 'ONESIDED', 'ZERO', 0.01],
    ['NORMAL', 'ONESIDED', 'ZERO', 0.97],
    ['HIGH', 'ONESIDED', 'ZERO', 0.01],
    ['ZERO', 'NORMAL', 'LOW', 0.01],
    ['LOW', 'NORMAL', 'LOW', 0.01],
    ['NORMAL', 'NORMAL', 'LOW', 0.01],
    ['HIGH', 'NORMAL', 'LOW', 0.97],
    ['ZERO', 'ESOPHAGEAL', 'LOW', 0.97],
    ['LOW', 'ESOPHAGEAL', 'LOW', 0.01],
    ['NORMAL', 'ESOPHAGEAL', 'LOW', 0.01],
    ['HIGH', 'ESOPHAGEAL', 'LOW', 0.01],
    ['ZERO', 'ONESIDED', 'LOW', 0.6],
    ['LOW', 'ONESIDED', 'LOW', 0.38],
    ['NORMAL', 'ONESIDED', 'LOW', 0.01],
    ['HIGH', 'ONESIDED', 'LOW', 0.01],
    ['ZERO', 'NORMAL', 'NORMAL', 0.5],
    ['LOW', 'NORMAL', 'NORMAL', 0.48],
    ['NORMAL', 'NORMAL', 'NORMAL', 0.01],
    ['HIGH', 'NORMAL', 'NORMAL', 0.01],
    ['ZERO', 'ESOPHAGEAL', 'NORMAL', 0.5],
    ['LOW', 'ESOPHAGEAL', 'NORMAL', 0.48],
    ['NORMAL', 'ESOPHAGEAL', 'NORMAL', 0.01],
    ['HIGH', 'ESOPHAGEAL', 'NORMAL', 0.01],
    ['ZERO', 'ONESIDED', 'NORMAL', 0.97],
    ['LOW', 'ONESIDED', 'NORMAL', 0.01],
    ['NORMAL', 'ONESIDED', 'NORMAL', 0.01],
    ['HIGH', 'ONESIDED', 'NORMAL', 0.01],
    ['ZERO', 'NORMAL', 'HIGH', 0.01],
    ['LOW', 'NORMAL', 'HIGH', 0.97],
    ['NORMAL', 'NORMAL', 'HIGH', 0.01],
    ['HIGH', 'NORMAL', 'HIGH', 0.01],
    ['ZERO', 'ESOPHAGEAL', 'HIGH', 0.01],
    ['LOW', 'ESOPHAGEAL', 'HIGH', 0.01],
    ['NORMAL', 'ESOPHAGEAL', 'HIGH', 0.97],
    ['HIGH', 'ESOPHAGEAL', 'HIGH', 0.01],
    ['ZERO', 'ONESIDED', 'HIGH', 0.01],
    ['LOW', 'ONESIDED', 'HIGH', 0.01],
    ['NORMAL', 'ONESIDED', 'HIGH', 0.01],
    ['HIGH', 'ONESIDED', 'HIGH', 0.97],
])

F19 = Factor("P(FIO2)", [fio2])
F19.add_values([
    ['LOW', 0.05],
    ['NORMAL', 0.95],
])

F20 = Factor("P(PVSAT|FIO2, VENTALV)", [pvsat, fio2, ventalv])
F20.add_values([
    ['LOW', 'LOW', 'ZERO', 1.0],
    ['NORMAL', 'LOW', 'ZERO', 0.0],
    ['HIGH', 'LOW', 'ZERO', 0.0],
    ['LOW', 'NORMAL', 'ZERO', 0.99],
    ['NORMAL', 'NORMAL', 'ZERO', 0.01],
    ['HIGH', 'NORMAL', 'ZERO', 0.0],
    ['LOW', 'LOW', 'LOW', 0.95],
    ['NORMAL', 'LOW', 'LOW', 0.04],
    ['HIGH', 'LOW', 'LOW', 0.01],
    ['LOW', 'NORMAL', 'LOW', 0.95],
    ['NORMAL', 'NORMAL', 'LOW', 0.04],
    ['HIGH', 'NORMAL', 'LOW', 0.01],
    ['LOW', 'LOW', 'NORMAL', 1.0],
    ['NORMAL', 'LOW', 'NORMAL', 0.0],
    ['HIGH', 'LOW', 'NORMAL', 0.0],
    ['LOW', 'NORMAL', 'NORMAL', 0.95],
    ['NORMAL', 'NORMAL', 'NORMAL', 0.04],
    ['HIGH', 'NORMAL', 'NORMAL', 0.01],
    ['LOW', 'LOW', 'HIGH', 0.01],
    ['NORMAL', 'LOW', 'HIGH', 0.95],
    ['HIGH', 'LOW', 'HIGH', 0.04],
    ['LOW', 'NORMAL', 'HIGH', 0.01],
    ['NORMAL', 'NORMAL', 'HIGH', 0.01],
    ['HIGH', 'NORMAL', 'HIGH', 0.98],
])

F21 = Factor("P(SAO2|PVSAT, SHUNT)", [sao2, pvsat, shunt])
F21.add_values([
    ['LOW', 'LOW', 'NORMAL', 0.98],
    ['NORMAL', 'LOW', 'NORMAL', 0.01],
    ['HIGH', 'LOW', 'NORMAL', 0.01],
    ['LOW', 'NORMAL', 'NORMAL', 0.01],
    ['NORMAL', 'NORMAL', 'NORMAL', 0.98],
    ['HIGH', 'NORMAL', 'NORMAL', 0.01],
    ['LOW', 'HIGH', 'NORMAL', 0.01],
    ['NORMAL', 'HIGH', 'NORMAL', 0.01],
    ['HIGH', 'HIGH', 'NORMAL', 0.98],
    ['LOW', 'LOW', 'HIGH', 0.98],
    ['NORMAL', 'LOW', 'HIGH', 0.01],
    ['HIGH', 'LOW', 'HIGH', 0.01],
    ['LOW', 'NORMAL', 'HIGH', 0.98],
    ['NORMAL', 'NORMAL', 'HIGH', 0.01],
    ['HIGH', 'NORMAL', 'HIGH', 0.01],
    ['LOW', 'HIGH', 'HIGH', 0.69],
    ['NORMAL', 'HIGH', 'HIGH', 0.3],
    ['HIGH', 'HIGH', 'HIGH', 0.01],
])

F22 = Factor("P(PAP|PULMEMBOLUS)", [pap, pulmembolus])
F22.add_values([
    ['LOW', 'TRUE', 0.01],
    ['NORMAL', 'TRUE', 0.19],
    ['HIGH', 'TRUE', 0.8],
    ['LOW', 'FALSE', 0.05],
    ['NORMAL', 'FALSE', 0.9],
    ['HIGH', 'FALSE', 0.05],
])

F23 = Factor("P(PULMEMBOLUS)", [pulmembolus])
F23.add_values([
    ['TRUE', 0.01],
    ['FALSE', 0.99],
])

F24 = Factor("P(SHUNT|INTUBATION, PULMEMBOLUS)", [shunt, intubation, pulmembolus])
F24.add_values([
    ['NORMAL', 'NORMAL', 'TRUE', 0.1],
    ['HIGH', 'NORMAL', 'TRUE', 0.9],
    ['NORMAL', 'ESOPHAGEAL', 'TRUE', 0.1],
    ['HIGH', 'ESOPHAGEAL', 'TRUE', 0.9],
    ['NORMAL', 'ONESIDED', 'TRUE', 0.01],
    ['HIGH', 'ONESIDED', 'TRUE', 0.99],
    ['NORMAL', 'NORMAL', 'FALSE', 0.95],
    ['HIGH', 'NORMAL', 'FALSE', 0.05],
    ['NORMAL', 'ESOPHAGEAL', 'FALSE', 0.95],
    ['HIGH', 'ESOPHAGEAL', 'FALSE', 0.05],
    ['NORMAL', 'ONESIDED', 'FALSE', 0.05],
    ['HIGH', 'ONESIDED', 'FALSE', 0.95],
])

F25 = Factor("P(INTUBATION)", [intubation])
F25.add_values([
    ['NORMAL', 0.92],
    ['ESOPHAGEAL', 0.03],
    ['ONESIDED', 0.05],
])

F26 = Factor("P(PRESS|INTUBATION, KINKEDTUBE, VENTTUBE)", [press, intubation, kinkedtube, venttube])
F26.add_values([
    ['ZERO', 'NORMAL', 'TRUE', 'ZERO', 0.97],
    ['LOW', 'NORMAL', 'TRUE', 'ZERO', 0.01],
    ['NORMAL', 'NORMAL', 'TRUE', 'ZERO', 0.01],
    ['HIGH', 'NORMAL', 'TRUE', 'ZERO', 0.01],
    ['ZERO', 'ESOPHAGEAL', 'TRUE', 'ZERO', 0.01],
    ['LOW', 'ESOPHAGEAL', 'TRUE', 'ZERO', 0.3],
    ['NORMAL', 'ESOPHAGEAL', 'TRUE', 'ZERO', 0.49],
    ['HIGH', 'ESOPHAGEAL', 'TRUE', 'ZERO', 0.2],
    ['ZERO', 'ONESIDED', 'TRUE', 'ZERO', 0.01],
    ['LOW', 'ONESIDED', 'TRUE', 'ZERO', 0.01],
    ['NORMAL', 'ONESIDED', 'TRUE', 'ZERO', 0.08],
    ['HIGH', 'ONESIDED', 'TRUE', 'ZERO', 0.9],
    ['ZERO', 'NORMAL', 'FALSE', 'ZERO', 0.01],
    ['LOW', 'NORMAL', 'FALSE', 'ZERO', 0.01],
    ['NORMAL', 'NORMAL', 'FALSE', 'ZERO', 0.01],
    ['HIGH', 'NORMAL', 'FALSE', 'ZERO', 0.97],
    ['ZERO', 'ESOPHAGEAL', 'FALSE', 'ZERO', 0.97],
    ['LOW', 'ESOPHAGEAL', 'FALSE', 'ZERO', 0.01],
    ['NORMAL', 'ESOPHAGEAL', 'FALSE', 'ZERO', 0.01],
    ['HIGH', 'ESOPHAGEAL', 'FALSE', 'ZERO', 0.01],
    ['ZERO', 'ONESIDED', 'FALSE', 'ZERO', 0.1],
    ['LOW', 'ONESIDED', 'FALSE', 'ZERO', 0.84],
    ['NORMAL', 'ONESIDED', 'FALSE', 'ZERO', 0.05],
    ['HIGH', 'ONESIDED', 'FALSE', 'ZERO', 0.01],
    ['ZERO', 'NORMAL', 'TRUE', 'LOW', 0.05],
    ['LOW', 'NORMAL', 'TRUE', 'LOW', 0.25],
    ['NORMAL', 'NORMAL', 'TRUE', 'LOW', 0.25],
    ['HIGH', 'NORMAL', 'TRUE', 'LOW', 0.45],
    ['ZERO', 'ESOPHAGEAL', 'TRUE', 'LOW', 0.01],
    ['LOW', 'ESOPHAGEAL', 'TRUE', 'LOW', 0.15],
    ['NORMAL', 'ESOPHAGEAL', 'TRUE', 'LOW', 0.25],
    ['HIGH', 'ESOPHAGEAL', 'TRUE', 'LOW', 0.59],
    ['ZERO', 'ONESIDED', 'TRUE', 'LOW', 0.97],
    ['LOW', 'ONESIDED', 'TRUE', 'LOW', 0.01],
    ['NORMAL', 'ONESIDED', 'TRUE', 'LOW', 0.01],
    ['HIGH', 'ONESIDED', 'TRUE', 'LOW', 0.01],
    ['ZERO', 'NORMAL', 'FALSE', 'LOW', 0.01],
    ['LOW', 'NORMAL', 'FALSE', 'LOW', 0.29],
    ['NORMAL', 'NORMAL', 'FALSE', 'LOW', 0.3],
    ['HIGH', 'NORMAL', 'FALSE', 'LOW', 0.4],
    ['ZERO', 'ESOPHAGEAL', 'FALSE', 'LOW', 0.01],
    ['LOW', 'ESOPHAGEAL', 'FALSE', 'LOW', 0.01],
    ['NORMAL', 'ESOPHAGEAL', 'FALSE', 'LOW', 0.08],
    ['HIGH', 'ESOPHAGEAL', 'FALSE', 'LOW', 0.9],
    ['ZERO', 'ONESIDED', 'FALSE', 'LOW', 0.01],
    ['LOW', 'ONESIDED', 'FALSE', 'LOW', 0.01],
    ['NORMAL', 'ONESIDED', 'FALSE', 'LOW', 0.01],
    ['HIGH', 'ONESIDED', 'FALSE', 'LOW', 0.97],
    ['ZERO', 'NORMAL', 'TRUE', 'NORMAL', 0.97],
    ['LOW', 'NORMAL', 'TRUE', 'NORMAL', 0.01],
    ['NORMAL', 'NORMAL', 'TRUE', 'NORMAL', 0.01],
    ['HIGH', 'NORMAL', 'TRUE', 'NORMAL', 0.01],
    ['ZERO', 'ESOPHAGEAL', 'TRUE', 'NORMAL', 0.01],
    ['LOW', 'ESOPHAGEAL', 'TRUE', 'NORMAL', 0.97],
    ['NORMAL', 'ESOPHAGEAL', 'TRUE', 'NORMAL', 0.01],
    ['HIGH', 'ESOPHAGEAL', 'TRUE', 'NORMAL', 0.01],
    ['ZERO', 'ONESIDED', 'TRUE', 'NORMAL', 0.01],
    ['LOW', 'ONESIDED', 'TRUE', 'NORMAL', 0.01],
    ['NORMAL', 'ONESIDED', 'TRUE', 'NORMAL', 0.97],
    ['HIGH', 'ONESIDED', 'TRUE', 'NORMAL', 0.01],
    ['ZERO', 'NORMAL', 'FALSE', 'NORMAL', 0.01],
    ['LOW', 'NORMAL', 'FALSE', 'NORMAL', 0.01],
    ['NORMAL', 'NORMAL', 'FALSE', 'NORMAL', 0.01],
    ['HIGH', 'NORMAL', 'FALSE', 'NORMAL', 0.97],
    ['ZERO', 'ESOPHAGEAL', 'FALSE', 'NORMAL', 0.97],
    ['LOW', 'ESOPHAGEAL', 'FALSE', 'NORMAL', 0.01],
    ['NORMAL', 'ESOPHAGEAL', 'FALSE', 'NORMAL', 0.01],
    ['HIGH', 'ESOPHAGEAL', 'FALSE', 'NORMAL', 0.01],
    ['ZERO', 'ONESIDED', 'FALSE', 'NORMAL', 0.4],
    ['LOW', 'ONESIDED', 'FALSE', 'NORMAL', 0.58],
    ['NORMAL', 'ONESIDED', 'FALSE', 'NORMAL', 0.01],
    ['HIGH', 'ONESIDED', 'FALSE', 'NORMAL', 0.01],
    ['ZERO', 'NORMAL', 'TRUE', 'HIGH', 0.2],
    ['LOW', 'NORMAL', 'TRUE', 'HIGH', 0.75],
    ['NORMAL', 'NORMAL', 'TRUE', 'HIGH', 0.04],
    ['HIGH', 'NORMAL', 'TRUE', 'HIGH', 0.01],
    ['ZERO', 'ESOPHAGEAL', 'TRUE', 'HIGH', 0.2],
    ['LOW', 'ESOPHAGEAL', 'TRUE', 'HIGH', 0.7],
    ['NORMAL', 'ESOPHAGEAL', 'TRUE', 'HIGH', 0.09],
    ['HIGH', 'ESOPHAGEAL', 'TRUE', 'HIGH', 0.01],
    ['ZERO', 'ONESIDED', 'TRUE', 'HIGH', 0.97],
    ['LOW', 'ONESIDED', 'TRUE', 'HIGH', 0.01],
    ['NORMAL', 'ONESIDED', 'TRUE', 'HIGH', 0.01],
    ['HIGH', 'ONESIDED', 'TRUE', 'HIGH', 0.01],
    ['ZERO', 'NORMAL', 'FALSE', 'HIGH', 0.01],
    ['LOW', 'NORMAL', 'FALSE', 'HIGH', 0.9],
    ['NORMAL', 'NORMAL', 'FALSE', 'HIGH', 0.08],
    ['HIGH', 'NORMAL', 'FALSE', 'HIGH', 0.01],
    ['ZERO', 'ESOPHAGEAL', 'FALSE', 'HIGH', 0.01],
    ['LOW', 'ESOPHAGEAL', 'FALSE', 'HIGH', 0.01],
    ['NORMAL', 'ESOPHAGEAL', 'FALSE', 'HIGH', 0.38],
    ['HIGH', 'ESOPHAGEAL', 'FALSE', 'HIGH', 0.6],
    ['ZERO', 'ONESIDED', 'FALSE', 'HIGH', 0.01],
    ['LOW', 'ONESIDED', 'FALSE', 'HIGH', 0.01],
    ['NORMAL', 'ONESIDED', 'FALSE', 'HIGH', 0.01],
    ['HIGH', 'ONESIDED', 'FALSE', 'HIGH', 0.97],
])

F27 = Factor("P(DISCONNECT)", [disconnect])
F27.add_values([
    ['TRUE', 0.1],
    ['FALSE', 0.9],
])

F28 = Factor("P(MINVOLSET)", [minvolset])
F28.add_values([
    ['LOW', 0.05],
    ['NORMAL', 0.9],
    ['HIGH', 0.05],
])

F29 = Factor("P(VENTMACH|MINVOLSET)", [ventmach, minvolset])
F29.add_values([
    ['ZERO', 'LOW', 0.05],
    ['LOW', 'LOW', 0.93],
    ['NORMAL', 'LOW', 0.01],
    ['HIGH', 'LOW', 0.01],
    ['ZERO', 'NORMAL', 0.05],
    ['LOW', 'NORMAL', 0.01],
    ['NORMAL', 'NORMAL', 0.93],
    ['HIGH', 'NORMAL', 0.01],
    ['ZERO', 'HIGH', 0.05],
    ['LOW', 'HIGH', 0.01],
    ['NORMAL', 'HIGH', 0.01],
    ['HIGH', 'HIGH', 0.93],
])

F30 = Factor("P(VENTTUBE|DISCONNECT, VENTMACH)", [venttube, disconnect, ventmach])
F30.add_values([
    ['ZERO', 'TRUE', 'ZERO', 0.97],
    ['LOW', 'TRUE', 'ZERO', 0.01],
    ['NORMAL', 'TRUE', 'ZERO', 0.01],
    ['HIGH', 'TRUE', 'ZERO', 0.01],
    ['ZERO', 'FALSE', 'ZERO', 0.97],
    ['LOW', 'FALSE', 'ZERO', 0.01],
    ['NORMAL', 'FALSE', 'ZERO', 0.01],
    ['HIGH', 'FALSE', 'ZERO', 0.01],
    ['ZERO', 'TRUE', 'LOW', 0.97],
    ['LOW', 'TRUE', 'LOW', 0.01],
    ['NORMAL', 'TRUE', 'LOW', 0.01],
    ['HIGH', 'TRUE', 'LOW', 0.01],
    ['ZERO', 'FALSE', 'LOW', 0.97],
    ['LOW', 'FALSE', 'LOW', 0.01],
    ['NORMAL', 'FALSE', 'LOW', 0.01],
    ['HIGH', 'FALSE', 'LOW', 0.01],
    ['ZERO', 'TRUE', 'NORMAL', 0.97],
    ['LOW', 'TRUE', 'NORMAL', 0.01],
    ['NORMAL', 'TRUE', 'NORMAL', 0.01],
    ['HIGH', 'TRUE', 'NORMAL', 0.01],
    ['ZERO', 'FALSE', 'NORMAL', 0.01],
    ['LOW', 'FALSE', 'NORMAL', 0.97],
    ['NORMAL', 'FALSE', 'NORMAL', 0.01],
    ['HIGH', 'FALSE', 'NORMAL', 0.01],
    ['ZERO', 'TRUE', 'HIGH', 0.01],
    ['LOW', 'TRUE', 'HIGH', 0.01],
    ['NORMAL', 'TRUE', 'HIGH', 0.97],
    ['HIGH', 'TRUE', 'HIGH', 0.01],
    ['ZERO', 'FALSE', 'HIGH', 0.01],
    ['LOW', 'FALSE', 'HIGH', 0.01],
    ['NORMAL', 'FALSE', 'HIGH', 0.01],
    ['HIGH', 'FALSE', 'HIGH', 0.97],
])

F31 = Factor("P(VENTLUNG|INTUBATION, KINKEDTUBE, VENTTUBE)", [ventlung, intubation, kinkedtube, venttube])
F31.add_values([
    ['ZERO', 'NORMAL', 'TRUE', 'ZERO', 0.97],
    ['LOW', 'NORMAL', 'TRUE', 'ZERO', 0.01],
    ['NORMAL', 'NORMAL', 'TRUE', 'ZERO', 0.01],
    ['HIGH', 'NORMAL', 'TRUE', 'ZERO', 0.01],
    ['ZERO', 'ESOPHAGEAL', 'TRUE', 'ZERO', 0.95],
    ['LOW', 'ESOPHAGEAL', 'TRUE', 'ZERO', 0.03],
    ['NORMAL', 'ESOPHAGEAL', 'TRUE', 'ZERO', 0.01],
    ['HIGH', 'ESOPHAGEAL', 'TRUE', 'ZERO', 0.01],
    ['ZERO', 'ONESIDED', 'TRUE', 'ZERO', 0.4],
    ['LOW', 'ONESIDED', 'TRUE', 'ZERO', 0.58],
    ['NORMAL', 'ONESIDED', 'TRUE', 'ZERO', 0.01],
    ['HIGH', 'ONESIDED', 'TRUE', 'ZERO', 0.01],
    ['ZERO', 'NORMAL', 'FALSE', 'ZERO', 0.3],
    ['LOW', 'NORMAL', 'FALSE', 'ZERO', 0.68],
    ['NORMAL', 'NORMAL', 'FALSE', 'ZERO', 0.01],
    ['HIGH', 'NORMAL', 'FALSE', 'ZERO', 0.01],
    ['ZERO', 'ESOPHAGEAL', 'FALSE', 'ZERO', 0.97],
    ['LOW', 'ESOPHAGEAL', 'FALSE', 'ZERO', 0.01],
    ['NORMAL', 'ESOPHAGEAL', 'FALSE', 'ZERO', 0.01],
    ['HIGH', 'ESOPHAGEAL', 'FALSE', 'ZERO', 0.01],
    ['ZERO', 'ONESIDED', 'FALSE', 'ZERO', 0.97],
    ['LOW', 'ONESIDED', 'FALSE', 'ZERO', 0.01],
    ['NORMAL', 'ONESIDED', 'FALSE', 'ZERO', 0.01],
    ['HIGH', 'ONESIDED', 'FALSE', 'ZERO', 0.01],
    ['ZERO', 'NORMAL', 'TRUE', 'LOW', 0.97],
    ['LOW', 'NORMAL', 'TRUE', 'LOW', 0.01],
    ['NORMAL', 'NORMAL', 'TRUE', 'LOW', 0.01],
    ['HIGH', 'NORMAL', 'TRUE', 'LOW', 0.01],
    ['ZERO', 'ESOPHAGEAL', 'TRUE', 'LOW', 0.97],
    ['LOW', 'ESOPHAGEAL', 'TRUE', 'LOW', 0.01],
    ['NORMAL', 'ESOPHAGEAL', 'TRUE', 'LOW', 0.01],
    ['HIGH', 'ESOPHAGEAL', 'TRUE', 'LOW', 0.01],
    ['ZERO', 'ONESIDED', 'TRUE', 'LOW', 0.97],
    ['LOW', 'ONESIDED', 'TRUE', 'LOW', 0.01],
    ['NORMAL', 'ONESIDED', 'TRUE', 'LOW', 0.01],
    ['HIGH', 'ONESIDED', 'TRUE', 'LOW', 0.01],
    ['ZERO', 'NORMAL', 'FALSE', 'LOW', 0.95],
    ['LOW', 'NORMAL', 'FALSE', 'LOW', 0.03],
    ['NORMAL', 'NORMAL', 'FALSE', 'LOW', 0.01],
    ['HIGH', 'NORMAL', 'FALSE', 'LOW', 0.01],
    ['ZERO', 'ESOPHAGEAL', 'FALSE', 'LOW', 0.5],
    ['LOW', 'ESOPHAGEAL', 'FALSE', 'LOW', 0.48],
    ['NORMAL', 'ESOPHAGEAL', 'FALSE', 'LOW', 0.01],
    ['HIGH', 'ESOPHAGEAL', 'FALSE', 'LOW', 0.01],
    ['ZERO', 'ONESIDED', 'FALSE', 'LOW', 0.3],
    ['LOW', 'ONESIDED', 'FALSE', 'LOW', 0.68],
    ['NORMAL', 'ONESIDED', 'FALSE', 'LOW', 0.01],
    ['HIGH', 'ONESIDED', 'FALSE', 'LOW', 0.01],
    ['ZERO', 'NORMAL', 'TRUE', 'NORMAL', 0.97],
    ['LOW', 'NORMAL', 'TRUE', 'NORMAL', 0.01],
    ['NORMAL', 'NORMAL', 'TRUE', 'NORMAL', 0.01],
    ['HIGH', 'NORMAL', 'TRUE', 'NORMAL', 0.01],
    ['ZERO', 'ESOPHAGEAL', 'TRUE', 'NORMAL', 0.01],
    ['LOW', 'ESOPHAGEAL', 'TRUE', 'NORMAL', 0.97],
    ['NORMAL', 'ESOPHAGEAL', 'TRUE', 'NORMAL', 0.01],
    ['HIGH', 'ESOPHAGEAL', 'TRUE', 'NORMAL', 0.01],
    ['ZERO', 'ONESIDED', 'TRUE', 'NORMAL', 0.01],
    ['LOW', 'ONESIDED', 'TRUE', 'NORMAL', 0.01],
    ['NORMAL', 'ONESIDED', 'TRUE', 'NORMAL', 0.97],
    ['HIGH', 'ONESIDED', 'TRUE', 'NORMAL', 0.01],
    ['ZERO', 'NORMAL', 'FALSE', 'NORMAL', 0.01],
    ['LOW', 'NORMAL', 'FALSE', 'NORMAL', 0.01],
    ['NORMAL', 'NORMAL', 'FALSE', 'NORMAL', 0.01],
    ['HIGH', 'NORMAL', 'FALSE', 'NORMAL', 0.97],
    ['ZERO', 'ESOPHAGEAL', 'FALSE', 'NORMAL', 0.97],
    ['LOW', 'ESOPHAGEAL', 'FALSE', 'NORMAL', 0.01],
    ['NORMAL', 'ESOPHAGEAL', 'FALSE', 'NORMAL', 0.01],
    ['HIGH', 'ESOPHAGEAL', 'FALSE', 'NORMAL', 0.01],
    ['ZERO', 'ONESIDED', 'FALSE', 'NORMAL', 0.97],
    ['LOW', 'ONESIDED', 'FALSE', 'NORMAL', 0.01],
    ['NORMAL', 'ONESIDED', 'FALSE', 'NORMAL', 0.01],
    ['HIGH', 'ONESIDED', 'FALSE', 'NORMAL', 0.01],
    ['ZERO', 'NORMAL', 'TRUE', 'HIGH', 0.97],
    ['LOW', 'NORMAL', 'TRUE', 'HIGH', 0.01],
    ['NORMAL', 'NORMAL', 'TRUE', 'HIGH', 0.01],
    ['HIGH', 'NORMAL', 'TRUE', 'HIGH', 0.01],
    ['ZERO', 'ESOPHAGEAL', 'TRUE', 'HIGH', 0.97],
    ['LOW', 'ESOPHAGEAL', 'TRUE', 'HIGH', 0.01],
    ['NORMAL', 'ESOPHAGEAL', 'TRUE', 'HIGH', 0.01],
    ['HIGH', 'ESOPHAGEAL', 'TRUE', 'HIGH', 0.01],
    ['ZERO', 'ONESIDED', 'TRUE', 'HIGH', 0.97],
    ['LOW', 'ONESIDED', 'TRUE', 'HIGH', 0.01],
    ['NORMAL', 'ONESIDED', 'TRUE', 'HIGH', 0.01],
    ['HIGH', 'ONESIDED', 'TRUE', 'HIGH', 0.01],
    ['ZERO', 'NORMAL', 'FALSE', 'HIGH', 0.01],
    ['LOW', 'NORMAL', 'FALSE', 'HIGH', 0.97],
    ['NORMAL', 'NORMAL', 'FALSE', 'HIGH', 0.01],
    ['HIGH', 'NORMAL', 'FALSE', 'HIGH', 0.01],
    ['ZERO', 'ESOPHAGEAL', 'FALSE', 'HIGH', 0.01],
    ['LOW', 'ESOPHAGEAL', 'FALSE', 'HIGH', 0.01],
    ['NORMAL', 'ESOPHAGEAL', 'FALSE', 'HIGH', 0.97],
    ['HIGH', 'ESOPHAGEAL', 'FALSE', 'HIGH', 0.01],
    ['ZERO', 'ONESIDED', 'FALSE', 'HIGH', 0.01],
    ['LOW', 'ONESIDED', 'FALSE', 'HIGH', 0.01],
    ['NORMAL', 'ONESIDED', 'FALSE', 'HIGH', 0.01],
    ['HIGH', 'ONESIDED', 'FALSE', 'HIGH', 0.97],
])

F32 = Factor("P(VENTALV|INTUBATION, VENTLUNG)", [ventalv, intubation, ventlung])
F32.add_values([
    ['ZERO', 'NORMAL', 'ZERO', 0.97],
    ['LOW', 'NORMAL', 'ZERO', 0.01],
    ['NORMAL', 'NORMAL', 'ZERO', 0.01],
    ['HIGH', 'NORMAL', 'ZERO', 0.01],
    ['ZERO', 'ESOPHAGEAL', 'ZERO', 0.01],
    ['LOW', 'ESOPHAGEAL', 'ZERO', 0.97],
    ['NORMAL', 'ESOPHAGEAL', 'ZERO', 0.01],
    ['HIGH', 'ESOPHAGEAL', 'ZERO', 0.01],
    ['ZERO', 'ONESIDED', 'ZERO', 0.01],
    ['LOW', 'ONESIDED', 'ZERO', 0.01],
    ['NORMAL', 'ONESIDED', 'ZERO', 0.97],
    ['HIGH', 'ONESIDED', 'ZERO', 0.01],
    ['ZERO', 'NORMAL', 'LOW', 0.01],
    ['LOW', 'NORMAL', 'LOW', 0.01],
    ['NORMAL', 'NORMAL', 'LOW', 0.01],
    ['HIGH', 'NORMAL', 'LOW', 0.97],
    ['ZERO', 'ESOPHAGEAL', 'LOW', 0.97],
    ['LOW', 'ESOPHAGEAL', 'LOW', 0.01],
    ['NORMAL', 'ESOPHAGEAL', 'LOW', 0.01],
    ['HIGH', 'ESOPHAGEAL', 'LOW', 0.01],
    ['ZERO', 'ONESIDED', 'LOW', 0.01],
    ['LOW', 'ONESIDED', 'LOW', 0.97],
    ['NORMAL', 'ONESIDED', 'LOW', 0.01],
    ['HIGH', 'ONESIDED', 'LOW', 0.01],
    ['ZERO', 'NORMAL', 'NORMAL', 0.01],
    ['LOW', 'NORMAL', 'NORMAL', 0.01],
    ['NORMAL', 'NORMAL', 'NORMAL', 0.97],
    ['HIGH', 'NORMAL', 'NORMAL', 0.01],
    ['ZERO', 'ESOPHAGEAL', 'NORMAL', 0.01],
    ['LOW', 'ESOPHAGEAL', 'NORMAL', 0.01],
    ['NORMAL', 'ESOPHAGEAL', 'NORMAL', 0.01],
    ['HIGH', 'ESOPHAGEAL', 'NORMAL', 0.97],
    ['ZERO', 'ONESIDED', 'NORMAL', 0.97],
    ['LOW', 'ONESIDED', 'NORMAL', 0.01],
    ['NORMAL', 'ONESIDED', 'NORMAL', 0.01],
    ['HIGH', 'ONESIDED', 'NORMAL', 0.01],
    ['ZERO', 'NORMAL', 'HIGH', 0.03],
    ['LOW', 'NORMAL', 'HIGH', 0.95],
    ['NORMAL', 'NORMAL', 'HIGH', 0.01],
    ['HIGH', 'NORMAL', 'HIGH', 0.01],
    ['ZERO', 'ESOPHAGEAL', 'HIGH', 0.01],
    ['LOW', 'ESOPHAGEAL', 'HIGH', 0.94],
    ['NORMAL', 'ESOPHAGEAL', 'HIGH', 0.04],
    ['HIGH', 'ESOPHAGEAL', 'HIGH', 0.01],
    ['ZERO', 'ONESIDED', 'HIGH', 0.01],
    ['LOW', 'ONESIDED', 'HIGH', 0.88],
    ['NORMAL', 'ONESIDED', 'HIGH', 0.1],
    ['HIGH', 'ONESIDED', 'HIGH', 0.01],
])

F33 = Factor("P(ARTCO2|VENTALV)", [artco2, ventalv])
F33.add_values([
    ['LOW', 'ZERO', 0.01],
    ['NORMAL', 'ZERO', 0.01],
    ['HIGH', 'ZERO', 0.98],
    ['LOW', 'LOW', 0.01],
    ['NORMAL', 'LOW', 0.01],
    ['HIGH', 'LOW', 0.98],
    ['LOW', 'NORMAL', 0.04],
    ['NORMAL', 'NORMAL', 0.92],
    ['HIGH', 'NORMAL', 0.04],
    ['LOW', 'HIGH', 0.9],
    ['NORMAL', 'HIGH', 0.09],
    ['HIGH', 'HIGH', 0.01],
])

F34 = Factor("P(CATECHOL|ARTCO2, INSUFFANESTH, SAO2, TPR)", [catechol, artco2, insuffanesth, sao2, tpr])
F34.add_values([
    ['NORMAL', 'LOW', 'TRUE', 'LOW', 'LOW', 0.01],
    ['HIGH', 'LOW', 'TRUE', 'LOW', 'LOW', 0.99],
    ['NORMAL', 'NORMAL', 'TRUE', 'LOW', 'LOW', 0.01],
    ['HIGH', 'NORMAL', 'TRUE', 'LOW', 'LOW', 0.99],
    ['NORMAL', 'HIGH', 'TRUE', 'LOW', 'LOW', 0.01],
    ['HIGH', 'HIGH', 'TRUE', 'LOW', 'LOW', 0.99],
    ['NORMAL', 'LOW', 'FALSE', 'LOW', 'LOW', 0.01],
    ['HIGH', 'LOW', 'FALSE', 'LOW', 'LOW', 0.99],
    ['NORMAL', 'NORMAL', 'FALSE', 'LOW', 'LOW', 0.01],
    ['HIGH', 'NORMAL', 'FALSE', 'LOW', 'LOW', 0.99],
    ['NORMAL', 'HIGH', 'FALSE', 'LOW', 'LOW', 0.01],
    ['HIGH', 'HIGH', 'FALSE', 'LOW', 'LOW', 0.99],
    ['NORMAL', 'LOW', 'TRUE', 'NORMAL', 'LOW', 0.01],
    ['HIGH', 'LOW', 'TRUE', 'NORMAL', 'LOW', 0.99],
    ['NORMAL', 'NORMAL', 'TRUE', 'NORMAL', 'LOW', 0.01],
    ['HIGH', 'NORMAL', 'TRUE', 'NORMAL', 'LOW', 0.99],
    ['NORMAL', 'HIGH', 'TRUE', 'NORMAL', 'LOW', 0.01],
    ['HIGH', 'HIGH', 'TRUE', 'NORMAL', 'LOW', 0.99],
    ['NORMAL', 'LOW', 'FALSE', 'NORMAL', 'LOW', 0.01],
    ['HIGH', 'LOW', 'FALSE', 'NORMAL', 'LOW', 0.99],
    ['NORMAL', 'NORMAL', 'FALSE', 'NORMAL', 'LOW', 0.01],
    ['HIGH', 'NORMAL', 'FALSE', 'NORMAL', 'LOW', 0.99],
    ['NORMAL', 'HIGH', 'FALSE', 'NORMAL', 'LOW', 0.01],
    ['HIGH', 'HIGH', 'FALSE', 'NORMAL', 'LOW', 0.99],
    ['NORMAL', 'LOW', 'TRUE', 'HIGH', 'LOW', 0.01],
    ['HIGH', 'LOW', 'TRUE', 'HIGH', 'LOW', 0.99],
    ['NORMAL', 'NORMAL', 'TRUE', 'HIGH', 'LOW', 0.01],
    ['HIGH', 'NORMAL', 'TRUE', 'HIGH', 'LOW', 0.99],
    ['NORMAL', 'HIGH', 'TRUE', 'HIGH', 'LOW', 0.01],
    ['HIGH', 'HIGH', 'TRUE', 'HIGH', 'LOW', 0.99],
    ['NORMAL', 'LOW', 'FALSE', 'HIGH', 'LOW', 0.05],
    ['HIGH', 'LOW', 'FALSE', 'HIGH', 'LOW', 0.95],
    ['NORMAL', 'NORMAL', 'FALSE', 'HIGH', 'LOW', 0.05],
    ['HIGH', 'NORMAL', 'FALSE', 'HIGH', 'LOW', 0.95],
    ['NORMAL', 'HIGH', 'FALSE', 'HIGH', 'LOW', 0.01],
    ['HIGH', 'HIGH', 'FALSE', 'HIGH', 'LOW', 0.99],
    ['NORMAL', 'LOW', 'TRUE', 'LOW', 'NORMAL', 0.01],
    ['HIGH', 'LOW', 'TRUE', 'LOW', 'NORMAL', 0.99],
    ['NORMAL', 'NORMAL', 'TRUE', 'LOW', 'NORMAL', 0.01],
    ['HIGH', 'NORMAL', 'TRUE', 'LOW', 'NORMAL', 0.99],
    ['NORMAL', 'HIGH', 'TRUE', 'LOW', 'NORMAL', 0.01],
    ['HIGH', 'HIGH', 'TRUE', 'LOW', 'NORMAL', 0.99],
    ['NORMAL', 'LOW', 'FALSE', 'LOW', 'NORMAL', 0.05],
    ['HIGH', 'LOW', 'FALSE', 'LOW', 'NORMAL', 0.95],
    ['NORMAL', 'NORMAL', 'FALSE', 'LOW', 'NORMAL', 0.05],
    ['HIGH', 'NORMAL', 'FALSE', 'LOW', 'NORMAL', 0.95],
    ['NORMAL', 'HIGH', 'FALSE', 'LOW', 'NORMAL', 0.01],
    ['HIGH', 'HIGH', 'FALSE', 'LOW', 'NORMAL', 0.99],
    ['NORMAL', 'LOW', 'TRUE', 'NORMAL', 'NORMAL', 0.05],
    ['HIGH', 'LOW', 'TRUE', 'NORMAL', 'NORMAL', 0.95],
    ['NORMAL', 'NORMAL', 'TRUE', 'NORMAL', 'NORMAL', 0.05],
    ['HIGH', 'NORMAL', 'TRUE', 'NORMAL', 'NORMAL', 0.95],
    ['NORMAL', 'HIGH', 'TRUE', 'NORMAL', 'NORMAL', 0.01],
    ['HIGH', 'HIGH', 'TRUE', 'NORMAL', 'NORMAL', 0.99],
    ['NORMAL', 'LOW', 'FALSE', 'NORMAL', 'NORMAL', 0.05],
    ['HIGH', 'LOW', 'FALSE', 'NORMAL', 'NORMAL', 0.95],
    ['NORMAL', 'NORMAL', 'FALSE', 'NORMAL', 'NORMAL', 0.05],
    ['HIGH', 'NORMAL', 'FALSE', 'NORMAL', 'NORMAL', 0.95],
    ['NORMAL', 'HIGH', 'FALSE', 'NORMAL', 'NORMAL', 0.01],
    ['HIGH', 'HIGH', 'FALSE', 'NORMAL', 'NORMAL', 0.99],
    ['NORMAL', 'LOW', 'TRUE', 'HIGH', 'NORMAL', 0.05],
    ['HIGH', 'LOW', 'TRUE', 'HIGH', 'NORMAL', 0.95],
    ['NORMAL', 'NORMAL', 'TRUE', 'HIGH', 'NORMAL', 0.05],
    ['HIGH', 'NORMAL', 'TRUE', 'HIGH', 'NORMAL', 0.95],
    ['NORMAL', 'HIGH', 'TRUE', 'HIGH', 'NORMAL', 0.01],
    ['HIGH', 'HIGH', 'TRUE', 'HIGH', 'NORMAL', 0.99],
    ['NORMAL', 'LOW', 'FALSE', 'HIGH', 'NORMAL', 0.05],
    ['HIGH', 'LOW', 'FALSE', 'HIGH', 'NORMAL', 0.95],
    ['NORMAL', 'NORMAL', 'FALSE', 'HIGH', 'NORMAL', 0.05],
    ['HIGH', 'NORMAL', 'FALSE', 'HIGH', 'NORMAL', 0.95],
    ['NORMAL', 'HIGH', 'FALSE', 'HIGH', 'NORMAL', 0.01],
    ['HIGH', 'HIGH', 'FALSE', 'HIGH', 'NORMAL', 0.99],
    ['NORMAL', 'LOW', 'TRUE', 'LOW', 'HIGH', 0.7],
    ['HIGH', 'LOW', 'TRUE', 'LOW', 'HIGH', 0.3],
    ['NORMAL', 'NORMAL', 'TRUE', 'LOW', 'HIGH', 0.7],
    ['HIGH', 'NORMAL', 'TRUE', 'LOW', 'HIGH', 0.3],
    ['NORMAL', 'HIGH', 'TRUE', 'LOW', 'HIGH', 0.1],
    ['HIGH', 'HIGH', 'TRUE', 'LOW', 'HIGH', 0.9],
    ['NORMAL', 'LOW', 'FALSE', 'LOW', 'HIGH', 0.7],
    ['HIGH', 'LOW', 'FALSE', 'LOW', 'HIGH', 0.3],
    ['NORMAL', 'NORMAL', 'FALSE', 'LOW', 'HIGH', 0.7],
    ['HIGH', 'NORMAL', 'FALSE', 'LOW', 'HIGH', 0.3],
    ['NORMAL', 'HIGH', 'FALSE', 'LOW', 'HIGH', 0.1],
    ['HIGH', 'HIGH', 'FALSE', 'LOW', 'HIGH', 0.9],
    ['NORMAL', 'LOW', 'TRUE', 'NORMAL', 'HIGH', 0.7],
    ['HIGH', 'LOW', 'TRUE', 'NORMAL', 'HIGH', 0.3],
    ['NORMAL', 'NORMAL', 'TRUE', 'NORMAL', 'HIGH', 0.7],
    ['HIGH', 'NORMAL', 'TRUE', 'NORMAL', 'HIGH', 0.3],
    ['NORMAL', 'HIGH', 'TRUE', 'NORMAL', 'HIGH', 0.1],
    ['HIGH', 'HIGH', 'TRUE', 'NORMAL', 'HIGH', 0.9],
    ['NORMAL', 'LOW', 'FALSE', 'NORMAL', 'HIGH', 0.95],
    ['HIGH', 'LOW', 'FALSE', 'NORMAL', 'HIGH', 0.05],
    ['NORMAL', 'NORMAL', 'FALSE', 'NORMAL', 'HIGH', 0.99],
    ['HIGH', 'NORMAL', 'FALSE', 'NORMAL', 'HIGH', 0.01],
    ['NORMAL', 'HIGH', 'FALSE', 'NORMAL', 'HIGH', 0.3],
    ['HIGH', 'HIGH', 'FALSE', 'NORMAL', 'HIGH', 0.7],
    ['NORMAL', 'LOW', 'TRUE', 'HIGH', 'HIGH', 0.95],
    ['HIGH', 'LOW', 'TRUE', 'HIGH', 'HIGH', 0.05],
    ['NORMAL', 'NORMAL', 'TRUE', 'HIGH', 'HIGH', 0.99],
    ['HIGH', 'NORMAL', 'TRUE', 'HIGH', 'HIGH', 0.01],
    ['NORMAL', 'HIGH', 'TRUE', 'HIGH', 'HIGH', 0.3],
    ['HIGH', 'HIGH', 'TRUE', 'HIGH', 'HIGH', 0.7],
    ['NORMAL', 'LOW', 'FALSE', 'HIGH', 'HIGH', 0.95],
    ['HIGH', 'LOW', 'FALSE', 'HIGH', 'HIGH', 0.05],
    ['NORMAL', 'NORMAL', 'FALSE', 'HIGH', 'HIGH', 0.99],
    ['HIGH', 'NORMAL', 'FALSE', 'HIGH', 'HIGH', 0.01],
    ['NORMAL', 'HIGH', 'FALSE', 'HIGH', 'HIGH', 0.3],
    ['HIGH', 'HIGH', 'FALSE', 'HIGH', 'HIGH', 0.7],
])

F35 = Factor("P(HR|CATECHOL)", [hr, catechol])
F35.add_values([
    ['LOW', 'NORMAL', 0.05],
    ['NORMAL', 'NORMAL', 0.9],
    ['HIGH', 'NORMAL', 0.05],
    ['LOW', 'HIGH', 0.01],
    ['NORMAL', 'HIGH', 0.09],
    ['HIGH', 'HIGH', 0.9],
])

F36 = Factor("P(CO|HR, STROKEVOLUME)", [co, hr, strokevolume])
F36.add_values([
    ['LOW', 'LOW', 'LOW', 0.98],
    ['NORMAL', 'LOW', 'LOW', 0.01],
    ['HIGH', 'LOW', 'LOW', 0.01],
    ['LOW', 'NORMAL', 'LOW', 0.95],
    ['NORMAL', 'NORMAL', 'LOW', 0.04],
    ['HIGH', 'NORMAL', 'LOW', 0.01],
    ['LOW', 'HIGH', 'LOW', 0.8],
    ['NORMAL', 'HIGH', 'LOW', 0.19],
    ['HIGH', 'HIGH', 'LOW', 0.01],
    ['LOW', 'LOW', 'NORMAL', 0.95],
    ['NORMAL', 'LOW', 'NORMAL', 0.04],
    ['HIGH', 'LOW', 'NORMAL', 0.01],
    ['LOW', 'NORMAL', 'NORMAL', 0.04],
    ['NORMAL', 'NORMAL', 'NORMAL', 0.95],
    ['HIGH', 'NORMAL', 'NORMAL', 0.01],
    ['LOW', 'HIGH', 'NORMAL', 0.01],
    ['NORMAL', 'HIGH', 'NORMAL', 0.04],
    ['HIGH', 'HIGH', 'NORMAL', 0.95],
    ['LOW', 'LOW', 'HIGH', 0.3],
    ['NORMAL', 'LOW', 'HIGH', 0.69],
    ['HIGH', 'LOW', 'HIGH', 0.01],
    ['LOW', 'NORMAL', 'HIGH', 0.01],
    ['NORMAL', 'NORMAL', 'HIGH', 0.3],
    ['HIGH', 'NORMAL', 'HIGH', 0.69],
    ['LOW', 'HIGH', 'HIGH', 0.01],
    ['NORMAL', 'HIGH', 'HIGH', 0.01],
    ['HIGH', 'HIGH', 'HIGH', 0.98],
])

F37 = Factor("P(BP|CO, TPR)", [bp, co, tpr])
F37.add_values([
    ['LOW', 'LOW', 'LOW', 0.98],
    ['NORMAL', 'LOW', 'LOW', 0.01],
    ['HIGH', 'LOW', 'LOW', 0.01],
    ['LOW', 'NORMAL', 'LOW', 0.98],
    ['NORMAL', 'NORMAL', 'LOW', 0.01],
    ['HIGH', 'NORMAL', 'LOW', 0.01],
    ['LOW', 'HIGH', 'LOW', 0.9],
    ['NORMAL', 'HIGH', 'LOW', 0.09],
    ['HIGH', 'HIGH', 'LOW', 0.01],
    ['LOW', 'LOW', 'NORMAL', 0.98],
    ['NORMAL', 'LOW', 'NORMAL', 0.01],
    ['HIGH', 'LOW', 'NORMAL', 0.01],
    ['LOW', 'NORMAL', 'NORMAL', 0.1],
    ['NORMAL', 'NORMAL', 'NORMAL', 0.85],
    ['HIGH', 'NORMAL', 'NORMAL', 0.05],
    ['LOW', 'HIGH', 'NORMAL', 0.05],
    ['NORMAL', 'HIGH', 'NORMAL', 0.2],
    ['HIGH', 'HIGH', 'NORMAL', 0.75],
    ['LOW', 'LOW', 'HIGH', 0.3],
    ['NORMAL', 'LOW', 'HIGH', 0.6],
    ['HIGH', 'LOW', 'HIGH', 0.1],
    ['LOW', 'NORMAL', 'HIGH', 0.05],
    ['NORMAL', 'NORMAL', 'HIGH', 0.4],
    ['HIGH', 'NORMAL', 'HIGH', 0.55],
    ['LOW', 'HIGH', 'HIGH', 0.01],
    ['NORMAL', 'HIGH', 'HIGH', 0.09],
    ['HIGH', 'HIGH', 'HIGH', 0.9],
])

# ── Bayesian Network ──────────────────────────────────────────────

alarm_network = BN("ALARM",
    [history, cvp, pcwp, hypovolemia, lvedvolume, lvfailure, strokevolume, errlowoutput, hrbp, hrekg, errcauter, hrsat, insuffanesth, anaphylaxis, tpr, expco2, kinkedtube, minvol, fio2, pvsat, sao2, pap, pulmembolus, shunt, intubation, press, disconnect, minvolset, ventmach, venttube, ventlung, ventalv, artco2, catechol, hr, co, bp],
    [F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12, F13, F14, F15, F16, F17, F18, F19, F20, F21, F22, F23, F24, F25, F26, F27, F28, F29, F30, F31, F32, F33, F34, F35, F36, F37])

if __name__ == '__main__':

    print("ALARM Network — Sample Queries")
    print("=" * 50)
    print()

    # Query 1: Prior probability of anaphylaxis
    print("Query 1: P(ANAPHYLAXIS) — prior probability")
    probs = VE(alarm_network, anaphylaxis, [])
    for i, val in enumerate(anaphylaxis.domain()):
        print(f"  P(ANAPHYLAXIS={val}) = {probs[i]:.4f}")
    print()

    # Query 2: P(ANAPHYLAXIS | BP=LOW)
    print("Query 2: P(ANAPHYLAXIS | BP=LOW)")
    bp.set_evidence("LOW")
    probs = VE(alarm_network, anaphylaxis, [bp])
    for i, val in enumerate(anaphylaxis.domain()):
        print(f"  P(ANAPHYLAXIS={val} | BP=LOW) = {probs[i]:.4f}")
    print()

    # Query 3: P(HYPOVOLEMIA | BP=LOW, HR=HIGH)
    print("Query 3: P(HYPOVOLEMIA | BP=LOW, HR=HIGH)")
    bp.set_evidence("LOW")
    hr.set_evidence("HIGH")
    probs = VE(alarm_network, hypovolemia, [bp, hr])
    for i, val in enumerate(hypovolemia.domain()):
        print(f"  P(HYPOVOLEMIA={val} | BP=LOW, HR=HIGH) = {probs[i]:.4f}")
    print()

    # Query 4: P(LVFAILURE | CVP=HIGH, PCWP=HIGH)
    print("Query 4: P(LVFAILURE | CVP=HIGH, PCWP=HIGH)")
    cvp.set_evidence("HIGH")
    pcwp.set_evidence("HIGH")
    probs = VE(alarm_network, lvfailure, [cvp, pcwp])
    for i, val in enumerate(lvfailure.domain()):
        print(f"  P(LVFAILURE={val} | CVP=HIGH, PCWP=HIGH) = {probs[i]:.4f}")
    print()