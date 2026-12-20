# Kako rade naši solveri

Repozitorij ima dva solvera za `A·x = b`, gdje je `A` rijetka, simetrična (ili Hermitska) i pozitivno definitna matrica:

| | Direktni: Cholesky | Iterativni: konjugovani gradijenti (CG) |
| --- | --- | --- |
| Ideja | Jednom rastavi `A` na `L·Lᴴ`, pa riješi dva trouglasta sistema | Popravlja približno rješenje dok greška ne padne ispod zadate |
| Brojevi | realni i kompleksni | realni; kompleksni Hermitski u ekvivalentnom realnom obliku dvostruke veličine |
| Tačnost | do zaokruživanja, oko 1e-16 | koliko se traži; u mjerenjima relativni rezidual 1e-10 |
| Memorija | raste sa popunjavanjem, može biti mnogo veća od `A` | malo više od `A` |
| Kad je bolji | loše uslovljene i srednje velike matrice, više desnih strana sa istom matricom | velike matrice čiji faktor `L` naraste mnogo više od `A`, npr. velike 3D mreže |
| Kod | `src/cholesky/`, `include/ssolve/cholesky.hpp` | `include/ssolve/cg.hpp`, `src/backends/` |

Glavni solver projekta je CG; direktni solver je dodat za loše uslovljene matrice. Na matricama iz zadatka (`pegase`) CG treba hiljade do desetine hiljada iteracija, a na `pegase_8` ne stigne do reziduala 1e-10 ni poslije 2n iteracija, dok ih direktni solver riješi za nekoliko milisekundi. CG se poredi sa Eigenovim `ConjugateGradient` (`./run.sh cg`): Eigenov sa Jacobi i sa `IncompleteCholesky` prekondicionerom, naš sa istim Jacobi prekondicionerom i naš sa IC(0) poslije RCM-a, u dva oblika: sa cijelim IC(0), čija trouglasta rješavanja idu na jednoj niti, i sa blok IC(0), gdje svaka nit ima svoj blok. Direktni solver se poredi sa svim direktnim solverima koje Eigen nudi (`./run.sh mjerenje`). Rezultati oba poređenja su u [README-u](../README.md).

## Direktni solver

### 1. Uređivanje

Pri eliminaciji nastaju nove nenule (popunjavanje). Koliko ih ima zavisi samo od redoslijeda redova, pa je dobar redoslijed najvažniji dio solvera.

1. **Sabijanje grafa** (`graph.cpp`). Redovi sa istom strukturom postaju jedan čvor. Mreže sa više nepoznatih po tački su ih pune: `ldoor` sa 952.203 reda ima samo 137.551 čvor.
2. **Minimalni stepen** (`amd_order.cpp`). U svakom koraku eliminiše čvor sa najmanje susjeda. Brz je i za većinu matrica odličan.
3. **Nested dissection** (`nested_dissection.cpp`). Nađe mali skup čvorova koji dijeli mrežu na dvije nezavisne polovine, polovine uredi isto tako, a separator ide na kraj. Sporiji je, ali na velikim mrežama daje mnogo manje popunjavanja. Na `G3_circuit` smanjuje broj operacija sa 3,0·10¹¹ na 0,5·10¹¹.

Dvije stvari poboljšavaju nested dissection:

- **Mali dijelovi vide separatore oko sebe.** Dijelove do 5.000 redova uređuje minimalni stepen. On uz njih dobije i susjedne čvorove iz separatora (halo), koje ne eliminiše, ali ih broji u stepen. Bez toga bi čvorove uz rub birao prerano.
- **Traženje separatora se ponavlja gdje se isplati.** Separator od `s` redova u faktorizaciji košta oko `s³` operacija. Zato se za velike separatore proba do deset puta i uzme se najmanji.

U odnosu na našu prvu verziju nested dissectiona, broj operacija je na `ldoor` manji za 16%, na `apache2` za 18%, a na `inline_1` za 13%.

Solver uvijek krene minimalnim stepenom. Nested dissection proba samo ako bi faktorizacija trajala bar dvostruko duže od njega, a na malim grafovima (ispod 50.000 čvorova) pet puta duže, jer tamo manje uštedi. Ako je već prvi separator prevelik, kao u slučajnim grafovima, odmah odustane. Na kraju zadrži bolji redoslijed.

Minimalni stepen radi na jednoj niti, jer svaki korak zavisi od prethodnog. Nested dissection ima tri izvora paralelizma:

- **polovine su nezavisne**, pa svaka ide u svoj zadatak, i tako na svakom nivou;
- **veliki graf niti ukrupnjavaju zajedno** (od 10.000 čvorova). Bez toga bi prva podjela, u kojoj još nema polovina, išla na jednoj niti;
- **više proba za isti separator** ide istovremeno.

Redoslijed ne zavisi od broja niti.

### 2. Simbolička analiza

Bez ijednog računanja vrijednosti odredi se cijela struktura faktora (`symbolic.cpp`):

- **eliminaciono stablo** kaže koja kolona zavisi od koje. Podstabla su nezavisna, i to je osnova paralelizacije;
- **broj nenula svake kolone** dobije se u vremenu skoro proporcionalnom veličini matrice, a ne faktora;
- **supernodi** su uzastopne kolone sa istom strukturom. Svaki je jedan gusti blok.

Stablo se podijeli na domene, to jest grupe podstabala sa dovoljno posla. Kolone jedne domene dodaju samo jedna drugoj, pa svaku domenu radi jedna nit. Ono malo što ide iznad domena sabere se na kraju. Petlje po svim redovima se dijele na komade od 8.192 (`team.hpp`).

### 3. Numerička faktorizacija

Postoje dvije, a solver bira po broju operacija po nenuli faktora:

- **Jednostavna** (`simple_factor.hpp`), red po red, kad je faktor vrlo rijedak (`pegase_2`, `pegase_6`). Nema troška oko blokova. Niti dijele podstabla, a redove iznad njih radi jedna nit.
- **Multifrontalna** (`multifrontal.hpp`), kad ima gustih blokova. Za svaki supernod sastavi gustu matricu (front), faktorizuje je i ostatak preda roditelju. Skoro sav posao je množenje gustih blokova (`dense_kernels.hpp`), koje dobro koristi keš i vektorske jedinice. Kolone širokog fronta idu u grupama od 192: kad je jedna grupa gotova, sve desno od nje promijeni se jednim velikim množenjem, koje se dijeli na niti po pločicama. Zato ova faktorizacija postiže desetak puta više operacija u sekundi od Eigenovog `SimplicialLLT`, koji radi broj po broj.

Paralelno radi na dva načina, sa OpenMP zadacima: nezavisna podstabla idu različitim nitima, a veliki frontovi pri korijenu se dijele na pločice. Sitna podstabla dijele jedan zadatak, jer bi hiljade zadataka koštale više od samog posla. Redoslijed sabiranja ne zavisi od niti, pa je rezultat **isti do zadnjeg bita** sa bilo kojim brojem niti.

### 4. Rješavanje

Naprijed kroz `L`, pa nazad kroz `Lᴴ`, po istom stablu i istim zadacima. Najviše vremena ode na čitanje faktora iz memorije, pa se u jednom prolazu obrade po četiri kolone. Jednom izračunat faktor može riješiti koliko god desnih strana.

## Iterativni solver (CG)

Ulaz je cijela matrica u CSR formatu. Program je pretvori u jedan od dva formata:

- **CSR**, sa indeksima skraćenim na 16 bita gdje je moguće;
- **SELL-C-σ**, gdje se redovi slične dužine pakuju zajedno, pa se više redova množi jednom vektorskom instrukcijom.

Svaka iteracija radi jedno množenje matrice i vektora, primjenu prekondicionera i nekoliko vektorskih operacija. Vektorske operacije su spojene tako da se kroz vektore prolazi što manje puta, jer je memorija usko grlo.

| Prekondicioner | Šta radi | Paralelna verzija |
| --- | --- | --- |
| Jacobi | dijeli sa dijagonalom | ista |
| SGS | simetrični Gauss-Seidel | po blokovima (`-bj`) |
| IC(0) | nepotpuni Cholesky bez popunjavanja | po blokovima |
| RCM + IC(0) | isto, poslije prenumerisanja koje skuplja nenule uz dijagonalu | po blokovima |

### Zašto je paralelan baš ovako

- **Redovi se dijele na komade jednakog posla**, oko 65.536 nenula plus redova. Niti ih uzimaju dinamički, što je na hibridnom procesoru 9 do 19% brže od statičke podjele.
- **Zbirovi se sabiraju uvijek istim redom**: svaki komad ima svoj, a spajaju se redom komada. Zato je rezultat isti sa bilo kojim brojem niti. Bez toga samo zaokruživanje može promijeniti broj iteracija za trećinu.
- **Trouglasti prekondicioneri rade po blokovima** (blok-Jacobi), jedan po niti. Veze između blokova se izostave, pa nema čekanja, uz nešto više iteracija. Druga mogućnost, nivoi zavisnosti, ne odgovara našim matricama: `thermal2` ima 1.239 nivoa, a poslije RCM-a 7.391. Sa barijerom od 5 µs samo bi čekanje trajalo oko 12 ms po iteraciji, uz 17,6 ms koliko traje cijela iteracija.
- **Granica ubrzanja je memorija.** Na laptopu i5-1335U jedna jezgra već čita oko 25 od mogućih 37,5 GB/s, pa više od 1,48 puta nije moguće.

Mjerenja: [OpenMP na i5-1335U](results/openmp-i5-1335U-linux.md), [profil po metodama](profiling-po-metodama.md). Sve komande za CG: [cg-komande.md](cg-komande.md).

## Provjere

- Jezgra direktnog solvera se poredi sa gustom eliminacijom urađenom po definiciji, na stotinama nasumičnih matrica.
- Rješenja se provjeravaju residualom koji računa kod odvojen od solvera.
- Svi testovi se pokreću i sa provjerama memorije (ASan, UBSan): `./run.sh test`.
- Faktor i rješenje se porede bit po bit za različite brojeve niti.
