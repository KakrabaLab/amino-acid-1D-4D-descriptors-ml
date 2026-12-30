"""generate_descriptors_corrected.py
Regenerates the 1D-4D descriptor table for the 20 standard amino acids (RDKit 2026.03.x).
Variants: published (as first submitted, "Glu" = C5H8O4), corrected (Glu = C5H9NO4; used in the revision),
          stereo (L configuration written explicitly), charged (pH 7 ionisation), charged_HIP (as charged, His protonated),
          sidechain_charged (ionised side chains, neutral backbone).
Usage: python generate_descriptors_corrected.py OUTDIR
"""
import re, sys, json, pickle, warnings
import numpy as np, pandas as pd
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, MACCSkeys, rdMolDescriptors as rd, rdFingerprintGenerator as FG
RDLogger.DisableLog("rdApp.*"); warnings.filterwarnings("ignore")
SEED = 20260914
PUB = {"Alanine": "CC(C(=O)O)N", "Arginine": "C(CC(C(=O)O)N)CN=C(N)N", "Asparagine": "C(C(C(=O)O)N)C(=O)N", "Aspartic Acid": "C(C(C(=O)O)N)C(=O)O", "Cysteine": "C(C(C(=O)O)N)S", "Glutamic Acid": "CCC(C(=O)O)C(=O)O", "Glutamine": "C(CC(=O)N)C(C(=O)O)N", "Glycine": "C(C(=O)O)N", "Histidine": "C(C(C(=O)O)N)C1=CN=CN1", "Isoleucine": "CCC(C)C(C(=O)O)N", "Leucine": "CC(C)CC(C(=O)O)N", "Lysine": "C(CCN)CC(C(=O)O)N", "Methionine": "CSCCC(C(=O)O)N", "Phenylalanine": "C1=CC=C(C=C1)CC(C(=O)O)N", "Proline": "C1CC(NC1)C(=O)O", "Serine": "C(C(C(=O)O)N)O", "Threonine": "CC(C(C(=O)O)N)O", "Tryptophan": "C1=CC=C2C(=C1)C(=CN2)CC(C(=O)O)N", "Tyrosine": "C1=CC(=CC=C1CC(C(=O)O)N)O", "Valine": "CC(C)C(C(=O)O)N"}
COR = dict(PUB, **{"Glutamic Acid": "C(CC(=O)O)C(C(=O)O)N"})
STE = {"Alanine":"C[C@H](N)C(=O)O","Arginine":"N[C@@H](CCCN=C(N)N)C(=O)O","Asparagine":"N[C@@H](CC(N)=O)C(=O)O","Aspartic Acid":"N[C@@H](CC(=O)O)C(=O)O",
"Cysteine":"N[C@@H](CS)C(=O)O","Glutamic Acid":"N[C@@H](CCC(=O)O)C(=O)O","Glutamine":"N[C@@H](CCC(N)=O)C(=O)O","Glycine":"NCC(=O)O","Histidine":"N[C@@H](Cc1cnc[nH]1)C(=O)O",
"Isoleucine":"CC[C@H](C)[C@H](N)C(=O)O","Leucine":"CC(C)C[C@H](N)C(=O)O","Lysine":"NCCCC[C@H](N)C(=O)O","Methionine":"CSCC[C@H](N)C(=O)O","Phenylalanine":"N[C@@H](Cc1ccccc1)C(=O)O",
"Proline":"O=C(O)[C@@H]1CCCN1","Serine":"N[C@@H](CO)C(=O)O","Threonine":"C[C@@H](O)[C@H](N)C(=O)O","Tryptophan":"N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O","Tyrosine":"N[C@@H](Cc1ccc(O)cc1)C(=O)O","Valine":"CC(C)[C@H](N)C(=O)O"}
SC_CH = dict(COR, **{"Arginine":"C(CC(C(=O)O)N)C[NH+]=C(N)N","Lysine":"C(CC[NH3+])CC(C(=O)O)N","Aspartic Acid":"C(C(C(=O)O)N)C(=O)[O-]","Glutamic Acid":"C(CC(=O)[O-])C(C(=O)O)N"})
def zw(s):
    m = Chem.MolFromSmiles(s); p = Chem.MolFromSmarts("[NX3;H2,H1;!$(N=*)][CX4;H1,H2][CX3](=O)[OX2H1]")
    h = m.GetSubstructMatches(p); assert len(h) == 1, (s, h)
    n, _, _, _, o = h[0]; a = m.GetAtomWithIdx(n); a.SetFormalCharge(1); a.SetNumExplicitHs(a.GetTotalNumHs()+1); a.SetNoImplicit(True)
    m.GetAtomWithIdx(o).SetFormalCharge(-1); m.UpdatePropertyCache(); return Chem.MolToSmiles(m)
CHG = {k: zw(v) for k, v in SC_CH.items()}
HIP = dict(CHG, Histidine=zw("C(C(C(=O)O)N)C1=C[NH+]=CN1"))
def f1d(m):
    A=list(m.GetAtoms());n=len(A);r={}
    r['1D_ExactMolWt']=Descriptors.ExactMolWt(m);r['1D_AverageMolWt']=Descriptors.MolWt(m)
    r['1D_TotalAtomCount']=n;r['1D_HeavyAtomCount']=m.GetNumHeavyAtoms()
    z=np.array([a.GetAtomicNum() for a in A])
    for s,k in dict(H=1,C=6,N=7,O=8,S=16).items(): r[f'1D_{s}_Count']=(z==k).sum();r[f'1D_{s}_Fraction']=(z==k).mean()
    het=((z!=1)&(z!=6)).sum();ar=np.array([a.GetIsAromatic() for a in A])*1;ri=np.array([a.IsInRing() for a in A])*1
    r['1D_HeteroAtomCount']=het;r['1D_AromaticAtomCount']=ar.sum();r['1D_RingAtomCount']=ri.sum()
    r['1D_HeteroAtomFraction']=het/n;r['1D_AromaticAtomFraction']=ar.mean();r['1D_RingAtomFraction']=ri.mean()
    c=(z==6).sum();r['1D_HeteroatomToCarbonRatio']=het/c;r['1D_HydrogenToCarbonRatio']=(z==1).sum()/c
    P=dict(AtomicNumber=z,AtomicMass=[a.GetMass() for a in A],Degree=[a.GetDegree() for a in A],TotalValence=[a.GetTotalValence() for a in A],FormalCharge=[a.GetFormalCharge() for a in A],Hybridization=[int(a.GetHybridization()) for a in A],AromaticFlag=ar,RingFlag=ri)
    for k,v in P.items():
        v=np.array(v,float)
        for s,x in dict(Mean=v.mean(),StdDev=v.std(),Min=v.min(),Max=v.max(),Sum=v.sum(),Range=np.ptp(v)).items(): r[f'1D_{k}_{s}']=x
    return r

def vec(r,p,v):
    for i,x in enumerate(v): r[f'{p}_{i+1:04d}']=float(x)

def f2d(m):
    r={}
    for k,f in Descriptors._descList:
        try:r['2D_'+k]=float(f(m))
        except Exception:r['2D_'+k]=np.nan
    vec(r,'2D_AUTOCORR2D',rd.CalcAUTOCORR2D(m))
    inv=FG.GetMorganFeatureAtomInvGen()
    for nme,g in [('ECFP4',FG.GetMorganGenerator(radius=2,fpSize=2048)),('ECFP6',FG.GetMorganGenerator(radius=3,fpSize=2048)),('FCFP4',FG.GetMorganGenerator(radius=2,fpSize=2048,atomInvariantsGenerator=inv)),('FCFP6',FG.GetMorganGenerator(radius=3,fpSize=2048,atomInvariantsGenerator=inv)),('RDKPath',FG.GetRDKitFPGenerator(minPath=1,maxPath=7,fpSize=1024)),('AtomPair',FG.GetAtomPairGenerator(fpSize=512)),('TopologicalTorsion',FG.GetTopologicalTorsionGenerator(fpSize=512))]:
        vec(r,'2D_'+nme,list(g.GetFingerprint(m)))
    vec(r,'2D_MACCS',list(MACCSkeys.GenMACCSKeys(m)))
    return r

SC = dict(Asphericity=rd.CalcAsphericity, Eccentricity=rd.CalcEccentricity, InertialShapeFactor=rd.CalcInertialShapeFactor, NPR1=rd.CalcNPR1, NPR2=rd.CalcNPR2, PMI1=rd.CalcPMI1, PMI2=rd.CalcPMI2, PMI3=rd.CalcPMI3, RadiusOfGyration=rd.CalcRadiusOfGyration, SpherocityIndex=rd.CalcSpherocityIndex, PBF=rd.CalcPBF)
VF = dict(AUTOCORR3D=rd.CalcAUTOCORR3D, RDF=rd.CalcRDF, MORSE=rd.CalcMORSE, WHIM=rd.CalcWHIM, GETAWAY=rd.CalcGETAWAY)
def f3d(m, c):
    r = {"3D_"+k: f(m, confId=c) for k, f in SC.items()}
    for k, f in VF.items(): vec(r, "3D_"+k, f(m, confId=c))
    vec(r, "3D_USR", rd.GetUSR(m, confId=c)); vec(r, "3D_USRCAT", rd.GetUSRCAT(m, confId=c)); return r
def wq(x, w, q):
    o = np.argsort(x, kind="stable"); x, w = x[o], w[o]; cw = np.cumsum(w) - w/2; return np.interp(np.array(q)*w.sum(), cw, x)
def ens(rows, w=None):
    """nine ensemble statistics; only the scalar shape, 3D autocorrelation, RDF and MoRSE families are summarised"""
    d = pd.DataFrame(rows); d = d[[c for c in d if not re.match("3D_(WHIM|GETAWAY|USR)", c)]].astype(float).replace([np.inf, -np.inf], np.nan)
    X = d.values; o = {}
    if w is None:
        mu, sd = np.nanmean(X, 0), np.nanstd(X, 0); q = np.nanquantile(X, [.25, .5, .75], axis=0)
    else:
        w = w/w.sum(); mu = w@X; sd = np.sqrt(np.maximum(w@(X-mu)**2, 0)); q = np.array([wq(X[:, j], w, [.25, .5, .75]) for j in range(X.shape[1])]).T
    lo, hi = np.nanmin(X, 0), np.nanmax(X, 0)
    for j, c in enumerate(d):
        for s, v in dict(Mean=mu, StdDev=sd, Min=lo, Max=hi, Range=hi-lo, Median=q[1], Q25=q[0], Q75=q[2], IQR=q[2]-q[0]).items(): o["4D_"+c[3:]+"_"+s] = v[j]
    return o
def confs(m, seed=SEED):
    p = AllChem.ETKDGv3(); p.randomSeed = seed; p.useRandomCoords = True; p.pruneRmsThresh = 0.25
    ids = list(AllChem.EmbedMultipleConfs(m, 30, p))
    for c in ids: AllChem.MMFFOptimizeMolecule(m, mmffVariant="MMFF94s", confId=c, maxIters=500)
    pr = AllChem.MMFFGetMoleculeProperties(m, mmffVariant="MMFF94s")
    return ids, np.array([AllChem.MMFFGetMoleculeForceField(m, pr, confId=c).CalcEnergy() for c in ids])
def table(smiles, seed=SEED, extra=False):
    out = {}; info = {}; low = {}; boltz = {}
    for aa, s in smiles.items():
        m = Chem.AddHs(Chem.MolFromSmiles(s)); ids, E = confs(m, seed); F = [f3d(m, c) for c in ids]
        base = {**f1d(m), **f2d(m)}; e4 = ens(F); out[aa] = {**base, **F[0], **e4}
        info[aa] = dict(smiles=s, formula=rd.CalcMolFormula(m), mw=Descriptors.MolWt(m), charge=Chem.GetFormalCharge(m), n_conf=len(ids), rank_first=int((E < E[0]-1e-6).sum())+1, dE_first=float(E[0]-E.min()), n_within_3=int((E-E.min() <= 3).sum()))
        if extra:
            low[aa] = {**base, **F[int(E.argmin())], **e4}; w = np.exp(-(E-E.min())/0.593); boltz[aa] = {**base, **F[int(E.argmin())], **ens(F, w)}
            info[aa]["n_eff_boltz"] = float(w.sum()**2/(w**2).sum())
    f = lambda d: pd.DataFrame(d).T.astype(float)
    return (f(out), pd.DataFrame(info).T, f(low), f(boltz)) if extra else (f(out), pd.DataFrame(info).T)
if __name__ == "__main__":
    od = sys.argv[1]; print("RDKit", rdkit.__version__)
    R = {"rdkit": rdkit.__version__}
    R["published"] = table(PUB); t = table(COR, extra=True); R["corrected"] = t[:2]; R["lowestE"] = t[2]; R["boltz"] = t[3]
    for n, s in dict(stereo=STE, charged=CHG, charged_HIP=HIP, sidechain_charged=SC_CH).items(): R[n] = table(s)
    R["seeds"] = {s: table(COR, seed=s)[0] for s in range(1, 11)}
    pickle.dump(R, open(od+"/variants.pkl", "wb"))
