# Pannello esteso di co-folding sui recettori chemosensoriali

## Che cosa contiene

Co-folding con Boltz-2 (2.2.1) a partire dalla sola sequenza, su tutte le strutture
sperimentali di recettori chemosensoriali che hanno un ligando ortosterico verificato,
confrontato con la posa cristallografica.

- strutture candidate con ligando: 71
- incluse nel pannello: 53
- escluse: 18, con motivo in [pannello_esteso_escluse.csv]({{artifact:7ba7e3c2-aa8f-413b-a6fd-63a619dbc2c6}})
- analizzate: 51 (8WC5 escluso a posteriori, 8F76 in rilancio)

Composizione: 31 TAAR,
16 OR di vertebrato o consenso,
6 OR di insetto.
Split temporale: 27 pre-2025 contro 26 dal 2025.

## Come è stato costruito

**Selezione della catena e del ligando.** Per ogni struttura si cercano prima tutti i
gruppi eterogenei non appartenenti a una lista di additivi noti (lipidi, detergenti,
colesterolo, nucleotidi, ioni, crioprotettori, zuccheri di glicosilazione), poi si
sceglie la coppia catena-ligando con il maggior numero di atomi proteici entro 5 Å,
richiedendo almeno 8 contatti. Questo ordine — prima il ligando, poi la catena — evita
l'errore di selezionare la proteina G quando è più lunga del recettore.

**Sequenze.** Dal campo `_entity_poly.pdbx_seq_one_letter_code_can`, rimuovendo i tag
FLAG N-terminali. Nessuna ricostruzione di regioni mancanti.

**SMILES dei ligandi.** Dai file ideali del dizionario chimico PDB
(`files.rcsb.org/ligands/download/<codice>_ideal.sdf`), tutti e 35 i codici risolti.

**Predizione.** `boltz predict --diffusion_samples 5 --recycling_steps 3
--use_msa_server`, cioè gli stessi parametri del pannello pilota. Media ~174 s per
complesso su una RTX 4090.

**RMSD.** Allineamento globale di sequenza fra catena predetta e catena sperimentale,
sovrapposizione sui CA corrispondenti, applicazione della stessa trasformazione al
ligando predetto, poi RMSD invariante per simmetria con `rdMolAlign.CalcRMS` su
molecole a cui sono stati assegnati gli ordini di legame dal template SMILES. Quando i
conteggi atomici non coincidono (ligandi covalenti, atomi mancanti nel deposito) si
usa la sottostruttura comune massima, cercando il minimo su tutte le corrispondenze.

## Differenza rispetto al protocollo del pilota

Nel pilota la sovrapposizione del recettore riusciva male in 6 complessi su 16
(~6 Å di RMSD sul backbone contro ~1,9 Å ora), e quell'errore si sommava all'RMSD del
ligando. Ricalcolando i 16 complessi del pilota con il protocollo di questo pannello,
senza rifare alcuna predizione, il tasso di successo passa da **25,0% a 31,2%**; i
dieci complessi la cui sovrapposizione era già buona danno valori identici
(correlazione di Spearman 0,988). I numeri del pilota nel report vanno letti con
questa correzione.

## Risultati principali

| metrica | valore |
|---|---|
| rango 1 sotto 2 Å | 28/51 = 54,9% (IC95 Wilson 41,4-67,7) |
| migliore dei 5 campioni sotto 2 Å | 30/51 = 58,8% |
| RMSD mediano al rango 1 | 1,65 Å |
| TAAR | 23/30 = 76,7% |
| OR di vertebrato o consenso | 4/15 = 26,7% |
| OR di insetto | 1/6 = 16,7% |

Il tasso complessivo non va citato da solo: la differenza fra famiglie è forte
(Fisher p = 0,003) e il pannello non è bilanciato fra famiglie.

**Memorizzazione.** Split grezzo 64,0% (pre-2025) contro 46,2% (2025-2026),
Fisher p = 0,264. Aggiustando per famiglia e numero di atomi pesanti del ligando in
una regressione logistica, l'odds ratio del periodo è 1,43 (IC95 0,31-6,58, p = 0,644):
la differenza grezza è spiegata dalla composizione, non dal periodo. Resta
significativa la dimensione del ligando (coefficiente −0,317 per atomo, p = 0,019).

**Potenza.** Con 25 contro 26 complessi, la probabilità di rilevare al 5% un calo di
20 punti è 24%, di 30 punti 50%, di 40 punti 82%. Si può escludere un crollo massiccio,
non un effetto moderato.

**Calibrazione della confidenza.** Spearman fra RMSD e confidenza complessiva
−0,560 (p < 0,0001); con `ligand_iptm` −0,653 (p < 0,0001), su 51 complessi.

## Limiti dichiarati

- Il pannello è dominato dai TAAR, che hanno ligandi piccoli e risultano il caso facile.
  Ogni cifra aggregata va accompagnata dalla scomposizione per famiglia.
- Lo split temporale puro non isola la memorizzazione: la letteratura mostra che il 75%
  delle strutture recenti resta molto simile a qualcosa già visto in addestramento.
  Serve affiancare una stratificazione di similarità sulla tasca e sul ligando.
- I recettori consenso sintetici non sono recettori naturali; sono conteggiati nella
  famiglia OR di vertebrato o consenso e andrebbero trattati a parte in un'analisi di
  robustezza.
- 8WC5 è escluso perché il ligando depositato (tetrametilammonio) ha 4 atomi pesanti
  invece dei 5 del dizionario chimico: un metile non risolto rende l'RMSD non definibile.
- Il taglio al 2025-01-01 è un'approssimazione della data di addestramento dei modelli,
  non una data dichiarata dagli autori.

## File

- [pannello_esteso.csv]({{artifact:01a6f1b4-560d-43b2-8d81-125e538e22d8}}) — le 53 strutture curate
- [pannello_esteso_escluse.csv]({{artifact:7ba7e3c2-aa8f-413b-a6fd-63a619dbc2c6}}) — le 18 scartate
- [pannello_esteso_rmsd_per_complesso.csv]({{artifact:9f5a0c2b-6434-4196-83df-05fc4f7e21c8}}) — risultato per complesso
- [pannello_esteso_rmsd_per_modello.csv]({{artifact:338986a8-7397-47fd-8e3c-1d962ca7252f}}) — tutti i 260 modelli
- [analisi_pannello_esteso.txt]({{artifact:1d5c115f-1c8f-4a55-b59b-00aa16929c4d}}) — statistiche complete
- [figura_pannello_esteso.png]({{artifact:3b17ab06-7d22-4f95-a5b1-4a1cefaf7901}}) — figura
- [prova_pilota_per_complesso.csv]({{artifact:94246220-99d6-40ef-9d22-1b69d9dd0d9d}}) — i 16 del pilota ricalcolati
- [ext_input.tar.gz]({{artifact:2ee0de0c-5a14-480d-b2b4-9add0eb3c8cc}}) — input YAML
- [ext_riferimenti.tar.gz]({{artifact:43169256-dcee-478f-a052-bb751f703c4e}}) — mmCIF sperimentali
- [ext_tempi.csv]({{artifact:3d0db9fa-beee-4f2b-ad86-7266ff43f79a}}) — tempi di calcolo
