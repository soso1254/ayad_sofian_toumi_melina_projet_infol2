import numpy as np, matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import linregress
# Au lieu de faire 3 longues fonctions, on range nos 3 équations 
# (Ordre 0, 1 et 2) dans une simple liste nommée 'M' grâce au mot-clé 'lambda'.
M = [lambda t,k: k*t, lambda t,k: 1-np.exp(-k*t), lambda t,k: (k*t)/(1+k*t)]
def analyse(fichier, nom):
    # On lit le fichier CSV et on découpe nos colonnes (temps t, avancements X) en 2 lignes !
    data = np.loadtxt(fichier, skiprows=1)
    t, X_T, T = data[:,0], data[:,1:5].T, [293, 303, 313, 323]    
    # On prépare des variables pour mémoriser le MEILLEUR modèle (celui avec le plus grand R²)
    best_o, best_k, max_r2 = 0, [], -1    
    # On teste nos 3 modèles mathématiques (o = numéro de l'ordre, f = la formule)
    for o, f in enumerate(M):
        ks, r2s = [], []
        for X in X_T: # Pour chaque température...
            try:
                # curve_fit trouve le 'k' idéal. On force k à être positif avec bounds=(0, inf)
                k = curve_fit(f, t, X, p0=[1e-4], bounds=(0, np.inf))[0][0]
                # Calcul direct du R² (la note sur 20 du modèle) en une seule ligne mathématique
                r2s.append(1 - np.sum((X - f(t,k))**2) / np.sum((X - np.mean(X))**2))
            except: k = 1e-10; r2s.append(0) # Si le calcul plante, on donne un R² de 0
            ks.append(k)           
        # Si la moyenne de ce modèle bat notre record actuel (max_r2), il devient le nouveau champion !
        if np.mean(r2s) > max_r2: best_o, best_k, max_r2 = o, ks, np.mean(r2s)       
    print(f"\n=== {nom} | Ordre {best_o} | R²={max_r2:.4f} ===")    
    # --- TRACÉ CINÉTIQUE ---
    plt.figure(figsize=(8,4))
    ts = np.logspace(np.log10(min(t[t>0])), np.log10(max(t)), 300) # Crée un axe de temps très lisse    
    for i, (k, Ti) in enumerate(zip(best_k, T)):
        # Une liste avec les 3 formules de t1/2. Python choisit la bonne tout seul grâce à [best_o]
        print(f"T={Ti}K | k={k:.3e} | t1/2={[0.5/k, np.log(2)/k, 1/k][best_o]:.2f}s")
        plt.plot(t, X_T[i], 'o', label=f'Exp {Ti}K')          # Vrais points
        plt.plot(ts, M[best_o](ts,k), '-', label=f'Fit {Ti}K') # Courbe parfaite        
    # Titres et axes regroupés sur deux lignes séparées par des points-virgules (;) pour un code compact
    plt.xscale('log'); plt.title(f"{nom} (Ordre {best_o})"); plt.xlabel("Temps (s)"); plt.ylabel("Avancement X")
    plt.legend(); plt.grid(); plt.show()
    # --- THERMODYNAMIQUE (ARRHENIUS) ---
    # On fait une régression linéaire (linregress) entre 1/T et ln(k) pour trouver l'énergie d'activation
    lr = linregress(1/np.array(T), np.log(best_k))
    Ea, A = -lr.slope * 8.314, np.exp(lr.intercept)
    print(f"Ea={Ea/1000:.2f} kJ/mol | A={A:.2e}")    
    # On renvoie le résultat de notre enquête
    return best_o, Ea, A, 1/np.array(T), np.log(best_k)
# On lance la machine sur nos deux fichiers
r1 = analyse("donneo1.csv", "donneo1")
r2 = analyse("donneo2.csv", "donneo2")
# Tracé du grand graphique final pour comparer visuellement les deux expériences
plt.figure(figsize=(8,4))
for (o, Ea, A, invT, lnk), c, n in zip([r1, r2], ['b', 'r'], ['donneo1', 'donneo2']):
    plt.plot(invT, lnk, c+'o', label=f'{n} Exp')
    plt.plot(invT, np.log(A) - (Ea/8.314)*invT, c+'-', label=f'{n} Fit (Ea={Ea/1000:.1f})')
plt.title("Comparaison Loi d'Arrhenius"); plt.xlabel("1/T (K⁻¹)"); plt.ylabel("ln(k)"); plt.legend(); plt.grid(); plt.show()
# On demande à l'utilisateur de taper ses valeurs au clavier
Tu = float(input("\nTempérature cible (K): "))
tu = float(input("Temps cible (s): "))
for (o, Ea, A, _, _), nom in zip([r1, r2], ['donneo1', 'donneo2']):
    # 1. On calcule le nouveau k avec l'équation d'Arrhenius
    k = A * np.exp(-Ea / (8.314 * Tu))
    # 2. On affiche le résultat. min(..., 1) empêche l'avancement de dépasser 1 (100%)
    print(f"{nom} | k={k:.3e} | t1/2={[0.5/k, np.log(2)/k, 1/k][o]:.2f}s | X={min(M[o](tu,k), 1):.4f}")
