# Rijetki linearni sistemi: naš Cholesky solver i Eigen

Projekat P08, Tim 1: Tarik Fetahović, Hamza Husović, Tarik Lolić, Muhammed Sait Kaya.

Solver rješava `A·x = b`, gdje je `A` rijetka, simetrična (ili Hermitska) i pozitivno definitna matrica. Radi sa realnim i kompleksnim brojevima, na jednoj ili više niti (OpenMP). Napisan je od početka, bez vanjskih biblioteka. Na svakoj matrici ga poredimo sa onim Eigenovim direktnim solverom koji je na njoj najbrži.

## Rezultati

Naš solver je na svih 11 izmjerenih matrica brži od najbržeg Eigenovog kad oba smiju koristiti više niti: 1,12–2,06 puta, u prosjeku 1,44. Na jednoj niti je brži na 10 matrica, do 1,43 puta, a na `pegase_6` je izjednačen. Prosjek je 1,22. Naš rezidual je svuda ispod 10⁻¹⁵.

| Matrica | Redova | Eigen, 1 nit | Eigen, više niti | Naš, 1 nit | Naš, više niti | Odnos, 1 nit | Odnos, više niti |
| --- | ---: | --- | --- | --- | --- | ---: | ---: |
| `pegase_2` | 18.482 | 12,7 ms (Cholmod, AMD) | 12,5 ms* (Cholmod, AMD, 6) | 10,1 ms | 9,69 ms (6) | **1,26×** | **1,30×** |
| `pegase_6` | 18.482 | 7,04 ms (Cholmod, AMD) | 6,97 ms (Cholmod, 4) | 6,83 ms* | 6,25 ms (6) | **1,03×** | **1,12×** |
| `pegase_8` | 18.482 | 36,2 ms (Cholmod) | 38,7 ms (Cholmod, 2) | 26,5 ms | 24,1 ms (2) | **1,37×** | **1,50×** |
| `ecology2` | 999.999 | 1,26 s (Pardiso, AMD) | 1,02 s (Pardiso, AMD, 2) | 995 ms | 696 ms (4) | **1,27×** | **1,46×** |
| `apache2` | 715.176 | 7,00 s (Cholmod, AMD) | 4,80 s (Pardiso, par. ND, 6) | 6,56 s | 3,99 s* (6) | **1,07×** | **1,20×** |
| `tmt_sym` | 726.713 | 1,63 s (Cholmod, AMD) | 1,51 s (Cholmod, AMD, 2) | 1,31 s | 1,03 s (6) | **1,25×** | **1,47×** |
| `G3_circuit` | 1.585.478 | 7,18 s (Pardiso) | 4,41 s (Pardiso, par. ND, 6) | 6,40 s | 3,82 s (6) | **1,12×** | **1,15×** |
| `hood` | 220.542 | 526 ms (Cholmod, AMD) | 512 ms (Cholmod, 2) | 368 ms* | 248 ms* (6) | **1,43×** | **2,06×** |
| `thermal2` | 1.228.045 | 2,49 s (Cholmod) | 2,49 s (Cholmod, 2) | 2,08 s | 1,59 s* (6) | **1,19×** | **1,57×** |
| `inline_1` | 503.712 | 6,87 s (Cholmod) | 5,24 s* (Pardiso, par. ND, 6) | 5,26 s | 3,28 s (6) | **1,30×** | **1,60×** |
| `ldoor` | 952.203 | 4,01 s (Cholmod, AMD) | 3,36 s (Pardiso, par. ND, 6) | 3,33 s | 2,01 s (6) | **1,20×** | **1,67×** |

Vrijeme je cijelo rješavanje, od matrice do `x`. „Više niti“ je najbolje od 2, 4 i 6 niti, a u zagradi je broj niti. Zadnja kolona poredi naš solver sa najbržim Eigenovim uopšte, i kad je to onaj na jednoj niti. Prosjeci su geometrijske sredine. Uz zvjezdicu su se dva prolaza mjerenja razlikovala više od 10%. AMD je minimalni stepen, a „par. ND“ paralelni nested dissection iz MKL-a. Prve tri matrice su profesorove. `pegase_2` i `pegase_8` su kompleksne, a `pegase_6` nema imaginarni dio, pa je svi solveri rješavaju kao realnu.

Gdje Eigen nije sporiji:

- **`pegase_6` na jednoj niti.** Razlika je 3%, što je u granicama šuma. Tu smo praktično izjednačeni.
- **Ista struktura, nove vrijednosti.** Dio prednosti dolazi iz naše brže analize. Kad je ona već urađena, CHOLMOD-u na jednoj niti treba 13% manje vremena na `inline_1`, a na `ldoor` i `tmt_sym` smo izjednačeni. Na više niti smo i tada brži na svim matricama.

Zašto poredimo sa bibliotekama koje Eigen poziva, a ne samo sa njegovim kodom: Eigenov vlastiti `SimplicialLLT` radi broj po broj, bez gustih blokova, pa je na `apache2` sporiji od našeg solvera 29 puta. Pošteno poređenje je ono sa CHOLMOD-om i MKL PARDISO-m, i to sa redoslijedom koji im na toj matrici najviše odgovara.

Ranija verzija ove tabele je pokazivala veće odnose, do 2,29 puta na `pegase_2`. CHOLMOD tada nije radio u najbržem načinu, Eigenu se mjerilo i kopiranje matrice u njegov format, a velike memorijske stranice je dobijao samo naš solver. To je ispravljeno, a `./run.sh provjera` ponavlja poređenje u programu koji se može pročitati za par minuta.

Mjereno je na laptopu (Intel i5-1335U, 8 GB memorije za WSL2, GCC 13.3, Eigen 5.0.1, MKL 2026.0.2, CHOLMOD 5.2.0). `Emilia_923` i `audikw_1` su preskočene jer nijednom solveru ne staju u memoriju. Laptop ima samo dva brza jezgra, pa se ubrzanje po nitima na njemu ne vidi dobro. Za to treba mjerenje na jačoj mašini.

Sve vrijednosti, po nitima i fazama, ispisuje `./run.sh rezultati`, a prikazuje `./run.sh ui`.

## Paralelizam

![Faktorizacija matrice G3_circuit na 6 niti](docs/niti.gif)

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

- [Kako rade naši solveri](docs/kako-radi.md): ideja, koraci i šta je paralelno
- [Literatura](docs/literatura.md): radovi po kojima je pisan kod i korištene biblioteke
- [CG solver: komande i mjerenja](docs/cg-komande.md): iterativni solver iz ranijih faza, sa VTune profilima
- Raniji izvještaji: [solver i optimizacije](docs/Paralelni%20solver%20rijetkih%20linearnih%20sistema%20Tim%201.pdf), [OpenMP](docs/Izvjestaj_OpenMP_6_12.pdf) i [mjerenja na AMD EPYC-u](results/OpenMP_AMD/OpenMP_mjerenja.pdf)

Stari fajlovi koji nisu potrebni za ponavljanje rezultata (izvozi profilera, rješenja, stari planovi) su pod oznakom [`prije-ciscenja`](https://github.com/mkaya95/PRS_Sparse_Linear_Systems_Solver/tree/prije-ciscenja).
