# Rijetki linearni sistemi: naš Cholesky solver i Eigen

Projekat P08, Tim 1: Tarik Fetahović, Hamza Husović, Tarik Lolić, Muhammed Sait Kaya.

Solver rješava `A·x = b`, gdje je `A` rijetka, simetrična (ili Hermitska) i pozitivno definitna matrica. Radi sa realnim i kompleksnim brojevima, na jednoj ili više niti (OpenMP). Napisan je od početka, bez vanjskih biblioteka. Na svakoj matrici ga poredimo sa onim Eigenovim direktnim solverom koji je na njoj najbrži.

Cijeli projekat, od zadatka do zaključaka, opisuje [završni izvještaj](docs/Zavrsni_izvjestaj_P08.pdf): sve četiri faze, zašto smo brži od Eigena i gdje nismo (sa dokazima iz mjerenja i koda), paralelizam, ograničenje memorijom i CG.

## Rezultati

Kad oba smiju koristiti više niti, naš solver je brži od najbržeg Eigenovog na 13 od 15 matrica, 1,15–3,01 puta, u prosjeku 1,53 bez `Emilia_923`. Na `pegase_6` je izjednačen, a na `Emilia_923`, najvećoj matrici, CHOLMOD-u treba 7% manje vremena. Na jednoj niti je brži na 11 matrica, do 1,49 puta, na `pegase_6`, `slucajni_graf` i `audikw_1` je izjednačen (razlika ispod 3%), a na `Emilia_923` CHOLMOD-u treba 15% manje vremena. Naš rezidual je svuda najviše 1,2·10⁻¹⁵.

| Matrica | Redova | Eigen, 1 nit | Eigen, više niti | Naš, 1 nit | Naš, više niti | Odnos, 1 nit | Odnos, više niti |
| --- | ---: | --- | --- | --- | --- | ---: | ---: |
| `pegase_2` | 18.482 | 11,6 ms (Cholmod, Eigen BLAS) | 11,6 ms (Cholmod, 8) | 8,82 ms | 7,63 ms (2) | **1,32×** | **1,52×** |
| `pegase_6` | 18.482 | 6,31 ms (Cholmod, AMD, Eigen BLAS) | 6,28 ms (Cholmod, AMD, 2) | 6,45 ms | 6,37 ms (2) | **0,98×** | **0,99×** |
| `pegase_8` | 18.482 | 38,3 ms (Cholmod, AMD, Eigen BLAS) | 38,1 ms (Cholmod, Eigen BLAS, 8) | 25,8 ms | 19,9 ms (4) | **1,49×** | **1,91×** |
| `slucajni_graf` | 8.000 | 196 ms (Cholmod, AMD, Eigen BLAS) | 110 ms (Cholmod, AMD, 8) | 191 ms | 94,3 ms (8) | **1,02×** | **1,17×** |
| `mreza_cvorista` | 40.000 | 584 ms (Cholmod, AMD, Eigen BLAS) | 374 ms* (Cholmod, AMD, 8) | 549 ms | 256 ms (8) | **1,06×** | **1,46×** |
| `ecology2` | 999.999 | 1,51 s (Cholmod, AMD, Eigen BLAS) | 1,14 s* (Pardiso, AMD, 8) | 1,16 s | 641 ms* (8) | **1,31×** | **1,78×** |
| `apache2` | 715.176 | 7,26 s (Cholmod, AMD, Eigen BLAS) | 3,97 s (Pardiso, par. ND, 8) | 6,17 s | 2,63 s (8) | **1,18×** | **1,51×** |
| `tmt_sym` | 726.713 | 1,81 s (Cholmod, AMD, Eigen BLAS) | 1,29 s (Pardiso, par. ND, 8) | 1,61 s | 1,09 s (8) | **1,13×** | **1,18×** |
| `G3_circuit` | 1.585.478 | 8,47 s (Pardiso) | 3,52 s (Pardiso, par. ND, 8) | 6,35 s | 3,05 s (8) | **1,33×** | **1,15×** |
| `hood` | 220.542 | 595 ms (Cholmod, AMD, Eigen BLAS) | 549 ms (Pardiso, par. ND, 8) | 416 ms | 182 ms (8) | **1,43×** | **3,01×** |
| `thermal2` | 1.228.045 | 3,06 s (Cholmod, Eigen BLAS) | 2,57 s (Pardiso, par. ND, 8) | 2,79 s | 1,97 s (8) | **1,10×** | **1,30×** |
| `Emilia_923` | 923.136 | 270 s (Cholmod, Eigen BLAS) | 139 s (Cholmod, 4) | 317 s | 151 s (4) | **0,85×** | **0,93×** |
| `inline_1` | 503.712 | 7,28 s (Cholmod, Eigen BLAS) | 4,63 s (Pardiso, par. ND, 8) | 5,43 s | 2,31 s (8) | **1,34×** | **2,00×** |
| `ldoor` | 952.203 | 4,38 s (Cholmod, AMD, Eigen BLAS) | 3,29 s (Pardiso, par. ND, 8) | 3,50 s | 1,49 s (4) | **1,25×** | **2,20×** |
| `audikw_1` | 943.695 | 134 s (Cholmod, Eigen BLAS) | 78,0 s (Cholmod, 4) | 136 s | 61,8 s (4) | **0,99×** | **1,26×** |

Vrijeme je cijelo rješavanje, od matrice do `x`. „Više niti“ je najbolje od 2, 4 i 8 niti, a u zagradi je broj niti. Zadnja kolona poredi naš solver sa najbržim Eigenovim uopšte, i kad je to onaj na jednoj niti. Prosjeci su geometrijske sredine. Uz zvjezdicu su se dva prolaza mjerenja razlikovala više od 10%. AMD je minimalni stepen, „par. ND“ paralelni nested dissection iz MKL-a, a „Eigen BLAS“ CHOLMOD sa gustim operacijama iz Eigena umjesto MKL-a, koji je pisan za Intelove procesore. Prve tri matrice su profesorove. `pegase_2` i `pegase_8` su kompleksne, a `pegase_6` nema imaginarni dio, pa je svi solveri rješavaju kao realnu. `slucajni_graf` i `mreza_cvorista` su grafovi bez malih separatora, na kojima naš način uređivanja nema prednost (`scripts/make_graphs.py`).

Odakle razlika, na primjeru `G3_circuit` sa 8 niti:

| | Analiza | Faktorizacija |
| --- | ---: | ---: |
| naš solver | 2,4 s | 0,55 s |
| CHOLMOD | 8,7 s | 5,3 s (sa 1 niti 3,2 s) |
| PARDISO, par. ND | 1,8 s | 1,5 s |

- **Analiza.** CHOLMOD redoslijed traži na jednoj niti i isproba više metoda, pa uzme najbolju. Naša analiza je jeftinija i dijelom paralelna.
- **Niti u faktorizaciji.** CHOLMOD-ov kod radi na jednoj niti, a niti koristi samo unutar gustih blokova iz BLAS-a. Zato mu više niti malo pomaže, a ponekad i odmaže. Mi istovremeno radimo nezavisne grane stabla eliminacije, a velike blokove dijelimo na pločice.
- **PARDISO** dijeli posao slično nama, ali na ovim matricama radi više: 91 milijardi operacija na `G3_circuit`, a mi 55. Na malim matricama ga uspori i stalni trošak pokretanja: na `pegase_8` mu samo analiza traje duže nego nama cijelo rješavanje.

Gdje Eigen nije sporiji:

- **`Emilia_923`.** CHOLMOD nađe redoslijed sa manje posla: 12,4 bilijuna operacija, a naš 16,6. Naša faktorizacija je po operaciji brža, ali ne toliko da to nadoknadi.
- **`pegase_6`, `slucajni_graf` i `audikw_1` na jednoj niti.** Razlika je unutar 3%, što je u granicama šuma.
- **Ista struktura, nove vrijednosti.** Dio prednosti dolazi iz naše brže analize. Kad je ona već urađena, CHOLMOD-u na jednoj niti treba manje vremena na `Emilia_923`, `inline_1` i `audikw_1` (do 16%). Na više niti smo i tada brži svuda osim na `Emilia_923`, a na `mreza_cvorista` smo izjednačeni.

Zašto poredimo sa bibliotekama koje Eigen poziva, a ne samo sa njegovim kodom: Eigenov vlastiti `SimplicialLLT` radi broj po broj, bez gustih blokova, pa je na `apache2` sporiji od našeg solvera 31 puta. Pošteno poređenje je ono sa CHOLMOD-om i MKL PARDISO-m, i to sa redoslijedom koji im na toj matrici najviše odgovara.

Ranija verzija ove tabele je pokazivala veće odnose, do 2,29 puta na `pegase_2`. CHOLMOD tada nije radio u najbržem načinu, Eigenu se mjerilo i kopiranje matrice u njegov format, a velike memorijske stranice je dobijao samo naš solver. To je ispravljeno, a `./run.sh provjera` ponavlja poređenje u programu koji se može pročitati za par minuta.

Mjereno je na laptopu sa AMD Ryzen 7 PRO 6850U (8 jezgara, 16 logičkih procesora), 48 GB memorije za WSL2, GCC 15.2, Eigen 5.0.1, MKL 2026.0.3 i CHOLMOD 5.3.4, na punjaču. Na `Emilia_923` i `audikw_1` su Eigenovi vlastiti solveri i varijante sa minimalnim stepenom preskočeni jer bi trajali satima, a PARDISO sa minimalnim stepenom na `Emilia_923` traži 55 GB. Ranije mjerenje na Intel i5-1335U je u `results/i5-1335U-wsl2/`.

Sve vrijednosti, po nitima i fazama, ispisuje `./run.sh rezultati`, a prikazuje `./run.sh ui`.

## Paralelizam

![Faktorizacija matrice G3_circuit na 8 niti](docs/niti.gif)

Ovo je snimak jedne stvarne faktorizacije (`G3_circuit`, 1,6 miliona redova). Lijevo je matrica kao graf, a boja pokazuje koja je nit izračunala taj dio. Desno se vidi šta svaka nit radi u tom trenutku. `./run.sh ui` ima isti snimak za svaku matricu i za više brojeva niti.

Svaki korak solvera ima nešto što niti mogu podijeliti:

| Korak | Šta ide istovremeno | Kod |
| --- | --- | --- |
| Uređivanje | Nested dissection podijeli graf na dvije nezavisne polovine, pa svaka ide svojoj niti. Niti zajedno i ukrupnjavaju velike grafove i probaju više separatora odjednom. Minimalni stepen ostaje na jednoj niti | `nested_dissection.cpp` |
| Analiza | Eliminaciono stablo se podijeli na podstabla. Njihove kolone se ne preklapaju, pa svaka nit obrađuje svoja | `symbolic.cpp` |
| Faktorizacija | Podstabla su nezavisni zadaci. Blok počinje kad se završe svi ispod njega, što prati atomski brojač. Veliki blokovi pri vrhu stabla se dijele na pločice 192 × 192 | `multifrontal.hpp` |
| Rješavanje | Isto stablo zadataka, prvo od listova ka korijenu, pa nazad | `multifrontal.hpp` |

Pločice su potrebne jer samo stablo nije dovoljno: zadnji, najveći blok bi radila jedna nit dok druge čekaju. Ukupan posao podijeljen najdužim lancem koraka koji čekaju jedan na drugi je granica koju nijedan broj niti ne može preći:

| Matrica | Samo nezavisni blokovi | Uz pločice |
| --- | ---: | ---: |
| `pegase_8` | 3,9× | 3,9× |
| `hood` | 3,5× | 10× |
| `thermal2` | 3,2× | 20× |
| `G3_circuit` | 6,5× | 86× |
| `apache2` | 4,5× | 143× |

Na maloj matrici kao što je `pegase_8` svi blokovi su mali, pa ih se ne isplati dijeliti. Na velikim je stvarna granica računar: kad rade sve niti, dijele memoriju i takt procesora, pa isti posao svakoj traje duže. Stranica to pokazuje odvojeno od čekanja.

Izmjereno ubrzanje na Ryzenu, `S(p) = T(1) / T(p)` za cijelo rješavanje:

| Matrica | S(2) | S(4) | S(8) | Faktorizacija, S(8) | Analiza, udio na 1 niti |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pegase_2` | 1,16 | 1,13 | 0,99 | 1,15 | 57% |
| `pegase_6` | 1,01 | 0,95 | 0,81 | 1,74 | 83% |
| `pegase_8` | 1,19 | 1,29 | 1,23 | 2,34 | 61% |
| `slucajni_graf` | 1,36 | 1,96 | 2,03 | 2,48 | 11% |
| `mreza_cvorista` | 1,39 | 1,92 | 2,15 | 2,57 | 12% |
| `ecology2` | 1,46 | 1,75 | 1,80 | 2,83 | 39% |
| `apache2` | 1,53 | 2,10 | 2,35 | 2,41 | 43% |
| `tmt_sym` | 1,23 | 1,40 | 1,47 | 3,10 | 58% |
| `G3_circuit` | 1,42 | 1,86 | 2,08 | 2,81 | 74% |
| `hood` | 1,55 | 2,14 | 2,28 | 2,48 | 25% |
| `thermal2` | 1,20 | 1,35 | 1,42 | 3,27 | 67% |
| `Emilia_923` | 1,46 | 2,10 | 2,09 | 2,09 | 2% |
| `inline_1` | 1,54 | 2,19 | 2,35 | 2,44 | 28% |
| `ldoor` | 1,65 | 2,34 | 2,17 | 2,12 | 28% |
| `audikw_1` | 1,53 | 2,20 | 2,12 | 2,10 | 5% |

- **Faktorizacija se dobro dijeli.** Na 8 niti je 2,1–3,3 puta brža nego na jednoj, osim na `pegase` matricama, gdje je cijeli posao oko desetinke milijarde operacija i nema ga šta dijeliti.
- **Analiza je sekvencijalni dio, kao u Amdahlovom zakonu.** Gdje solver izabere minimalni stepen, uređivanje radi jedna nit. Na `thermal2` je to dvije trećine vremena, pa ukupno ubrzanje ostaje 1,42 iako je faktorizacija 3,27 puta brža. Na `G3_circuit` solver bira nested dissection, koji je paralelan, pa je ukupno ubrzanje 2,08 iako analiza čini 74% vremena.
- **8 niti nije uvijek brže od 4** (`ldoor`, `audikw_1`, `Emilia_923`). Laptop ima ograničenu snagu: kad rade sva jezgra, takt pada, a memoriju dijele svi. U isti zid udaraju i biblioteke: na `Emilia_923` sa 8 niti CHOLMOD u faktorizaciji izračuna 86 milijardi operacija u sekundi, PARDISO 72, a naš solver 111.

Rezultat je do zadnjeg bita isti za svaki broj niti, jer redoslijed sabiranja ne zavisi od toga koja nit radi. To provjeravaju testovi.

Na stranici su za svaku matricu ubrzanje `S(p) = T(1) / T(p)`, efikasnost `S(p) / p` i sekvencijalni dio po Karp–Flattu, odvojeno za svaku fazu.

## Primjena: grijanje stana

![Temperatura u stanu tokom 18 sati grijanja](docs/grijanje.gif)

Solver ovdje uživo računa temperaturu u 184.320 tačaka jednog stana. Napolju je −5 °C. Stan se prvo zagrije, pa se otvori prozor u dnevnom boravku, pa se zatvori, i na kraju se izoluju vanjski zidovi. `./run.sh grijanje` otvara isti stan u browseru. U njemu se grijalice pomjeraju, prozori i vrata otvaraju, zidovi zidaju i ruše, a program može i naći najbolje mjesto za grijalicu.

Svaki korak od 20 sekundi je jedan sistem `A·x = b` sa istom matricom i novom desnom stranom, a matrica se mijenja samo kad se promijeni stan. Za to je direktni solver najbolji: u 18 sati grijanja ima 3.240 rješavanja, a samo 4 faktorizacije. Na laptopu, sa 4 niti, analiza traje oko 60 ms, faktorizacija 35 ms, a jedno rješavanje 5,5 ms.

Model je pojednostavljen: stan se gleda odozgo, zrak u sobi se miješa kao da jako dobro provodi toplotu, a sunca, ljudi i susjednih stanova nema. Opisan je u [`apps/heat_model.hpp`](apps/heat_model.hpp).

## Kako ponoviti rezultate

Potreban je Linux, ili WSL2 na Windowsu. Na Ubuntuu i Debianu:

```bash
sudo apt update && sudo apt install g++ git python3 python3-venv
git clone https://github.com/mkaya95/PRS_Sparse_Linear_Systems_Solver
cd PRS_Sparse_Linear_Systems_Solver

./run.sh setup            # cmake, Eigen, Intel MKL, CHOLMOD i tri profesorove matrice
./run.sh bench --quick    # poređenje na profesorovim matricama, oko 1 min
./run.sh provjera         # isto poređenje u jednom kratkom programu, bez ostatka našeg koda za mjerenje
./run.sh ui               # rezultati u browseru, na http://localhost:8008
./run.sh grijanje         # stan koji naš solver grije uživo
```

`setup` sve preuzima u folder projekta, pa `sudo` treba samo za prvu liniju. Intel MKL zauzima 1,1 GB. Bez njega i CHOLMOD-a (`./run.sh setup --bez-mkl`) poredi se samo sa Eigenovim vlastitim solverima.

| Komanda | Šta radi |
| --- | --- |
| `./run.sh test` | svi testovi, sa provjerama memorije (ASan i UBSan) |
| `./run.sh setup --sve` | preuzima i deset velikih matrica iz SuiteSparse kolekcije, nekoliko GB |
| `./run.sh bench` | poređenje na svim matricama iz foldera `data/` |
| `./run.sh mjerenje` | cijelo mjerenje za izvještaj: sve matrice iz `data/` i dva grafa na kojima naš solver nema prednost. Traje satima. Može se prekinuti, a kad se ponovo pokrene nastavlja gdje je stalo |
| `./run.sh cg` | isto za iterativni solver (CG): Eigenov CG sa Jacobi i sa IC prekondicionerom, naš sa istim Jacobijem, sa IC(0) i sa blok IC(0), na matricama do 20 miliona nenula, i propusnost memorije (STREAM) za svaki broj niti. Oko 3 sata |
| `./run.sh provjera ldoor 6` | kratka provjera na jednoj matrici iz foldera `data/`, sa 6 niti |
| `./run.sh prikaz` | slike matrica i snimak rada niti za stranicu |
| `./run.sh rezultati` | ponovo ispisuje sačuvane tabele |
| `./run.sh ui --izvoz prikaz.html` | cijela stranica kao jedan fajl, koji se otvara i bez servera |

Laptop neka bude na punjaču, a drugi programi zatvoreni. Na WSL2 je `/mnt/c` spor, pa projekat klonirajte u Linux folder, npr. `~/`. WSL2 uzima samo pola memorije računara. Za `Emilia_923` treba oko 33 GB, pa u fajl `.wslconfig` u svom Windows folderu upišite `[wsl2]` i ispod toga npr. `memory=48GB`, i pokrenite `wsl --shutdown`.

### Druga matrica

Stavite fajl u `data/` i navedite njegovo ime bez nastavka:

```bash
./run.sh bench --matrices moja_matrica
```

Podržana su dva formata:

- Matrix Market (`.mtx`);
- tekst (`.txt`) kao u profesorovim fajlovima: redovi `red kolona realni imaginarni` ili `red kolona vrijednost`, brojano od 1, sa oba trougla matrice.

Ako matrica nije simetrična ili nije pozitivno definitna, program to javi. Matrica se može dodati i na stranici, u dijelu Mjerenje. Ostale opcije, npr. `--threads 1,2,4,8` i `--repeat 20`, ispisuje `./run.sh bench --help`.

## Kako čitati rezultate

Svako mjerenje je cijelo rješavanje: **analiza** (redoslijed eliminacije i struktura faktora), **faktorizacija** (`A = L·Lᴴ`) i **rješavanje** dva trouglasta sistema. Kolona `odnos` kaže koliko je puta naš solver brži od najbržeg Eigenovog sa najviše toliko niti. Broj ispod 1 znači da je sporiji.

| Solver | Šta je | Niti |
| --- | --- | --- |
| Eigen SimplicialLLT, SimplicialLDLT | Eigenova vlastita faktorizacija | 1 |
| Eigen Cholmod | CHOLMOD (SuiteSparse) kroz Eigenov `CholmodDecomposition`, sa MKL BLAS-om. Sam bira metodu, a mjeri se i samo sa minimalnim stepenom (AMD). Na procesorima koji nisu Intelovi mjeri se i sa BLAS-om koji dolazi uz Eigen, jer MKL tamo može biti sporiji | više |
| Eigen Pardiso | Intel MKL PARDISO kroz Eigenov `PardisoLLT`, sa sva tri svoja redoslijeda | više |
| **naš Cholesky** | `src/cholesky/` | više |

Uslovi su isti za sve:

- svi solveri dobijaju istu matricu, istu desnu stranu i iste opcije kompajlera (`-O3 -march=native`). Matrica ih čeka u njihovom formatu, pa se kopiranje ne mjeri;
- svaki solver radi u svom procesu, sa nitima vezanim za jezgre;
- svi dobijaju istu vrstu memorije: stranice od 2 MB, a oslobođena memorija ostaje za sljedeće ponavljanje. Naš solver velike stranice traži sam, a biblioteke ne, pa bi bez ovoga dio razlike dolazio od operativnog sistema;
- ponavljanja idu u dva prolaza, drugi obrnutim redom. Ako se prolazi razlikuju više od 10%, uz rezultat piše `nestabilno`;
- vrijeme je medijan, a rezidual `‖b − A·x‖ / ‖b‖` računa kod odvojen od svih solvera. Rješenje se prihvata ako je ispod 10⁻¹⁰.

Rezultati se spremaju u `results/<mašina>/poredjenje.csv`, jedan red po ponavljanju, zajedno sa procesorom, verzijama i commitom.

## Stranica

`./run.sh ui` otvara prikaz svih matrica i rezultata. Sačuvani rezultati se vide i na Windowsu, bez kompajliranja: `python ui/server.py`.

- **Matrice**: sve o jednoj matrici. Ubrzanje i efikasnost po nitima i fazama, snimak rada niti, na šta niti troše vrijeme, izgled matrice prije i poslije uređivanja, njen faktor `L`, redoslijedi i poređenje sa drugim solverima.
- **Rezultati**: sve matrice u jednoj tabeli koja se može sortirati, i ubrzanje prema količini posla.
- **Metoda**: koraci solvera i njihova podjela na niti, animacija eliminacije na maloj mreži i poređenje sa iterativnim solverom (CG) iz prethodnih faza.
- **Primjena**: stan koji naš solver grije uživo. Bez kompajliranog programa vrti se snimak.
- **Mjerenje**: dodavanje svoje matrice i mjerenje na ovom računaru.

Svaki prikaz ima svoju adresu, npr. `http://localhost:8008/#matrice/hood`.

## Folderi

| Folder | Sadržaj |
| --- | --- |
| `src/cholesky/` | direktni solver: uređivanje, analiza, faktorizacija |
| `src/backends/`, `src/precond/` | iterativni solver (CG) iz ranijih faza |
| `include/ssolve/` | javni interfejs. Počnite od `cholesky.hpp` |
| `apps/`, `bench/` | programi i mjerenja, uključujući sve što poziva Eigen |
| `scripts/`, `ui/`, `run.sh` | poređenje, stranica i komande |
| `tests/` | testovi |
| `results/` | sačuvana mjerenja, po mašinama |

## Dokumenti

- [Završni izvještaj CPU faze](docs/Zavrsni_izvjestaj_P08.pdf): od zadatka do zaključaka, sa rastavljanjem razlike prema Eigenu i analizom memorije
- [Kako rade naši solveri](docs/kako-radi.md): ideja, koraci i šta je paralelno
- [Literatura](docs/literatura.md): radovi po kojima je pisan kod i korištene biblioteke
- [CG solver: komande i mjerenja](docs/cg-komande.md): iterativni solver iz ranijih faza, sa VTune profilima
- Raniji izvještaji: [solver i optimizacije](docs/Paralelni%20solver%20rijetkih%20linearnih%20sistema%20Tim%201.pdf), [OpenMP](docs/Izvjestaj_OpenMP_6_12.pdf) i [mjerenja na AMD EPYC-u](results/OpenMP_AMD/OpenMP_mjerenja.pdf)

Stari fajlovi koji nisu potrebni za ponavljanje rezultata (izvozi profilera, rješenja, stari planovi) su pod oznakom [`prije-ciscenja`](https://github.com/mkaya95/PRS_Sparse_Linear_Systems_Solver/tree/prije-ciscenja).
