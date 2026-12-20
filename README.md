# Paralelni solver rijetkih linearnih sistema: CG, Cholesky i Eigen

Projekat P08, Tim 1: Tarik Fetahović, Hamza Husović, Tarik Lolić, Muhammed Sait Kaya.

Rješavamo `A·x = b`, gdje je `A` velika, rijetka, simetrična (ili Hermitska) i pozitivno definitna matrica. Glavni solver je metoda konjugovanih gradijenata (CG), sekvencijalna i paralelna (OpenMP), sa pet prekondicionera. Kad su profesorove matrice pokazale da su za CG previše loše uslovljene, dodali smo i direktni solver, rijetku Cholesky faktorizaciju. Oba su napisana od početka, bez vanjskih biblioteka, za realne i kompleksne brojeve. CG poredimo sa Eigenovim `ConjugateGradient`, sa istim i sa Eigenovim najboljim prekondicionerom, a Cholesky sa svim direktnim solverima koje Eigen nudi.

Cijeli projekat, od zadatka do zaključaka, opisuje [završni izvještaj](docs/Zavrsni_izvjestaj_P08.pdf): profilisanje u VTune-u, zašto je CG ograničen memorijom, gdje smo brži od Eigena i zašto, a gdje nismo, paralelizam i kada je bolji CG, a kada direktni solver.

[CG: rezultati](#cg-rezultati) · [CG i memorija](#cg-i-memorija) · [Kada CG, a kada direktni](#kada-cg-a-kada-direktni-solver) · [Direktni solver](#direktni-solver-rezultati) · [Kako ponoviti](#kako-ponoviti-rezultate) · [Svaki dio posebno](#svaki-dio-posebno)

## CG: rezultati

Sva CG mjerenja su na laptopu sa procesorom AMD Ryzen 7 PRO 6850U (8 jezgara, 16 MB keša zadnjeg nivoa), sa 1, 2, 4 i 8 niti, do reziduala 10⁻¹⁰ (`results/Ryzen-7-PRO-6850U/cg.csv`). Vrijeme je od matrice u memoriji do rješenja, sa pravljenjem prekondicionera. Četiri matrice sa više od 20 miliona nenula nisu u ovom mjerenju, jer bi svako pokretanje trajalo minutama; o njima je dio [Kada CG, a kada direktni solver](#kada-cg-a-kada-direktni-solver).

### Isti prekondicioner: Jacobi

Eigenov `ConjugateGradient` i naš CG, oba sa Jacobi prekondicionerom, trebaju isti broj iteracija (do 1% razlike od zaokruživanja), pa se razlikuju samo po cijeni jedne iteracije i po tome šta dijele nitima.

| Matrica | Iteracija | Eigen, 1 nit | Eigen, više niti | Naš, 1 nit | Naš, više niti | Odnos, 1 nit | Odnos, više niti |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `slucajni_graf` | 24 | 1,89 ms | 1,00 ms (8) | 2,60 ms | 3,21 ms (2) | **0,73×** | **0,31×** |
| `mreza_cvorista` | 25 | 8,72 ms | 4,84 ms (4) | 14,1 ms | 8,70 ms (4) | **0,62×** | **0,56×** |
| `pegase_6` | 12.067 | 1,29 s | 697 ms (8) | 2,32 s | 1,73 s (2) | **0,56×** | **0,40×** |
| `pegase_2` | 31.425 | 11,3 s | 5,68 s* (8) | 24,4 s | 9,26 s* (8) | **0,46×** | **0,61×** |
| `pegase_8` | – | nije konv. | nije konv. | nije konv. | nije konv. | – | – |
| `ecology2` | 5.652 | 41,3 s | 33,9 s (4) | 37,7 s | 15,6 s (8) | **1,10×** | **2,17×** |
| `apache2` | 2.871 | 16,5 s | 12,9 s (4) | 19,0 s | 7,83 s (8) | **0,87×** | **1,65×** |
| `tmt_sym` | 3.795 | 29,1 s | 18,1 s (4) | 26,2 s | 10,6 s (8) | **1,11×** | **1,71×** |
| `G3_circuit` | 2.040 | 25,6 s | 20,9 s (4) | 29,0 s | 12,3 s (8) | **0,88×** | **1,70×** |
| `hood` | 4.359 | 29,0 s | 15,5 s (4) | 48,2 s | 17,9 s (8) | **0,60×** | **0,87×** |
| `thermal2` | 4.466 | 87,8 s | 46,8 s (8) | 78,6 s | 29,0 s (8) | **1,12×** | **1,61×** |

U zagradi je broj niti najbržeg rješavanja. Odnos je Eigenovo vrijeme podijeljeno našim, iznad 1 je naš brži; sa više niti se uzima Eigen sa bilo kojim brojem niti. Zvjezdica znači da su se dva prolaza razlikovala više od 10%. `pegase_8` ne konvergira do 10⁻¹⁰ ni za 2n iteracija ni kod Eigena ni kod nas.

- **Velike matrice** (`ecology2`, `apache2`, `tmt_sym`, `G3_circuit`, `hood` i `thermal2`: matrica i vektori ne staju u keš). Sa nitima je naš CG brži na 5 od 6, 1,61× do 2,17×, a na `hood` sporiji (0,87×). Eigen se sa nitima ubrza 1,22× do 1,88×, a naš CG 2,35× do 2,71×.
- **Jedna nit.** Naš CG je brži na `ecology2`, `tmt_sym` i `thermal2`, a sporiji na `apache2`, `G3_circuit` i `hood`. Na laptopu i5-1335U je isti kod bio brži na svih šest; razlog je [niže](#gdje-je-naš-cg-sporiji).
- **Male matrice** (`slucajni_graf`, `mreza_cvorista`, `pegase_6` i `pegase_2`) staju u keš, a jedna Eigenova iteracija traje najviše 0,36 ms. Tu je Eigen brži i na jednoj niti i sa nitima.

### Najbolji prekondicioneri

Naš najbolji prekondicioner je IC(0) poslije Reverse Cuthill–McKee prenumerisanja: sa jednom niti treba 2,18× do 20,9× manje iteracija od Jacobija. Ima dva oblika: cijeli IC(0), čija trouglasta rješavanja idu na jednoj niti dok niti dijele ostatak iteracije, i blok IC(0), gdje svaka nit ima svoj dijagonalni blok, pa je iteracija potpuno paralelna, ali treba više iteracija. Eigenov najbolji je `ConjugateGradient` sa njegovim `IncompleteCholesky` ili sa Jacobijem.

| Matrica | Najbrži Eigenov CG | Najbrži naš CG | Odnos |
| --- | --- | --- | ---: |
| `slucajni_graf` | 1,00 ms, Jacobi, 8 niti, 24 it. | 2,60 ms, Jacobi, 1 nit, 24 it. | **0,38×** |
| `mreza_cvorista` | 4,84 ms, Jacobi, 4 niti, 25 it. | 8,70 ms, Jacobi, 4 niti, 25 it. | **0,56×** |
| `pegase_6` | 697 ms, Jacobi, 8 niti, 12.228 it. | 357 ms, RCM + IC(0), 2 niti, 1.653 it. | **1,95×** |
| `pegase_2` | 5,68 s*, Jacobi, 8 niti, 31.544 it. | 3,01 s, blok IC(0), 4 niti, 5.538 it. | **1,88×** |
| `pegase_8` | nije konv. | nije konv. | – |
| `ecology2` | 33,9 s, Jacobi, 4 niti, 5.652 it. | 11,0 s, blok IC(0), 8 niti, 1.979 it. | **3,07×** |
| `apache2` | 12,9 s, Jacobi, 4 niti, 2.871 it. | 3,27 s, RCM + IC(0), 4 niti, 483 it. | **3,95×** |
| `tmt_sym` | 18,1 s, Jacobi, 4 niti, 3.790 it. | 5,75 s, RCM + IC(0), 4 niti, 694 it. | **3,15×** |
| `G3_circuit` | 20,9 s, Jacobi, 4 niti, 2.040 it. | 8,33 s, blok IC(0), 4 niti, 768 it. | **2,51×** |
| `hood` | 15,5 s, Jacobi, 4 niti, 4.352 it. | 2,88 s, RCM + IC(0), 4 niti, 209 it. | **5,40×** |
| `thermal2` | 46,8 s, Jacobi, 8 niti, 4.462 it. | 13,4 s, blok IC(0), 4 niti, 1.345 it. | **3,49×** |

Svaki je uzet sa najboljim brojem niti. Na velikim matricama je naš najbrži CG 2,51× do 5,40× brži od Eigenovog najbržeg: bolji prekondicioner vrijedi više od dodatnih niti.

### Zašto je naš CG brži

- **Manje bajtova po iteraciji.** Eigen svaku vektorsku operaciju radi u svom prolazu kroz memoriju: proizvod `A·p`, dva skalarna proizvoda, tri ažuriranja vektora, normu reziduala i Jacobi korak. Naš kod skalarni proizvod `p·Ap` računa u istom prolazu kao množenje, a sva ažuriranja i oba zbira u jednom prolazu. Jacobi rješava skalirani sistem `D⁻¹ᐟ²·A·D⁻¹ᐟ²`, čija se jedinična dijagonala ne čuva i ne množi. Na velikim matricama to je 1,10× do 1,46× manje bajtova po iteraciji. VTune je to potvrdio na i5-1335U: množenje matrice vektorom je kod oba isto (62 miliona instrukcija za 36 miliona taktova na `thermal2`), a Eigen po iteraciji 2,3 puta više puta promaši keš (882.000 prema 386.000).
- **Paralelna je cijela iteracija.** Eigenov `ConjugateGradient` sa OpenMP-om dijeli nitima samo množenje matrice vektorom; skalarni proizvodi i ažuriranja vektora idu na jednoj niti. Na `thermal2` je množenje oko polovine Eigenove iteracije, pa ni beskonačno mnogo niti ne bi ubrzalo Eigenov CG više od oko dva puta (Amdahlov zakon). Kod nas su i vektorske operacije i zbirovi podijeljeni na komade jednakog posla, koje niti uzimaju dinamički.
- **Manje saobraćaja kad niti dijele memoriju.** Sa više niti se rezultat množenja upisuje mimo keša (streaming stores), bez čitanja linije koju upis ionako prepisuje. Kad je svaka kolona do 32.767 mjesta od dijagonale, kolone se čuvaju kao 16-bitni pomaci od reda, dva bajta umjesto četiri po nenuli.
- **Bolji prekondicioner.** Eigenov `IncompleteCholesky` pomjera dijagonalu da bi faktor sigurno postojao, što ga udaljava od `A`, pa treba više iteracija od našeg IC(0), a trouglasta rješavanja su mu na jednoj niti. Naš faktor IC(0) je u jednostrukoj preciznosti, pa je prekondicioner za trećinu manji.

### Gdje je naš CG sporiji

- **Jedna nit na Ryzenu.** Maskirani kernel, koji je na Intelu uklonio pogrešna predviđanja grananja, čita vektor `x` AVX2 gather instrukcijom (`VGATHERDPD`). Na Intelovoj jezgri Golden Cove ona je 7 mikrooperacija, jedna na 2 takta, a na AMD-ovoj Zen 3 mikrokod od 23 mikrooperacije, jedna na 4 takta ([uops.info](https://uops.info/html-instr/VGATHERDPD_YMM_VSIB_XMM_YMM.html)). Eigenova iteracija na jednoj niti traje na Ryzenu i na i5-1335U skoro isto, a naša je na Ryzenu 1,37 do 1,97 puta sporija; najviše na `hood`, gdje gather radi najviše posla. Isti kod je na i5 i na `hood` bio 1,09× brži od Eigena. Ovo nismo izmjerili profilerom (VTune-ove analize mikroarhitekture rade samo na Intelu), pa je dokaz posredan. Popravka bi bila izbor kernela po procesoru.
- **`hood` sa nitima.** Red ima 49 nenula, pa množenje nosi skoro sve bajtove i Eigenovo paralelno množenje dostiže memoriju, a naše je i dalje sporije po bajtu.
- **Male matrice.** Kad sve stane u keš, odlučuju troškovi koje velike matrice ne vide: naš CG u svakoj iteraciji nekoliko puta pokreće i sinhronizuje niti, a Eigen jednom. Kompleksne matrice (`pegase_2`) naš CG rješava u realnom obliku dvostruke veličine, pa prenese i izračuna više od Eigenovog kompleksnog CG-a.

### Tehnike

| Tehnika | Šta donosi | Kod |
| --- | --- | --- |
| Maskirano čitanje reda sa AVX2 | nema petlje čija dužina zavisi od reda, pa ni pogrešnih predviđanja: bad speculation sa 22–34% na 0–8%, metode do 1,87× brže | [`masked_row.hpp`](include/ssolve/masked_row.hpp) |
| Skalirani Jacobi bez dijagonale | 14% manje matrice, jedan korak manje | [`jacobi_scaled.hpp`](include/ssolve/jacobi_scaled.hpp) |
| Spojene vektorske operacije | `p·Ap` u prolazu množenja, sva ažuriranja i oba zbira u jednom prolazu | [`backend.hpp`](include/ssolve/backend.hpp), [`omp_vectors.hpp`](src/backends/omp/omp_vectors.hpp) |
| Komadi jednakog posla, dinamički | na hibridnom i5-1335U 9–19% brže od statičke podjele | [`omp_vectors.hpp`](src/backends/omp/omp_vectors.hpp) |
| Zbirovi uvijek istim redom | rezultat i broj iteracija isti do bita za svaki broj niti | [`omp_vectors.hpp`](src/backends/omp/omp_vectors.hpp) |
| Upis mimo keša, 16-bitne kolone | manje bajtova kad niti dijele memoriju | [`omp_backend.cpp`](src/backends/omp/omp_backend.cpp) |
| IC(0) u jednostrukoj preciznosti, RCM | manje iteracija i trećina manje prekondicionera | [`ic0.cpp`](src/precond/ic0.cpp), [`reorder.cpp`](src/formats/reorder.cpp) |
| Blok-Jacobi IC(0) | trouglasta rješavanja na svim nitima | [`block_jacobi.cpp`](src/precond/block_jacobi.cpp) |
| SELL-C-σ format | redovi slične dužine se množe zajedno | [`sell.hpp`](include/ssolve/sell.hpp) |

Neke ideje nisu uspjele i izbačene su: grupisanje redova po dužini je zbunilo hardversko učitavanje unaprijed (13,8 umjesto 11,9 ms po iteraciji), a velike memorijske stranice su sve vektore stavile na iste adrese modulo 2 MB (15,3 umjesto 11,4 ms).

## CG i memorija

Iteracija CG-a za svaku nenulu pročita najmanje 12 bajtova (8 za vrijednost i 4 za kolonu) i uradi dvije operacije, a vektorska ažuriranja još manje: oko 0,15 operacija po bajtu. Ryzen sa svim jezgrama može uraditi oko 384 milijarde operacija u sekundi, a memorija mu daje oko 46 GB/s, pa je granica oko 8,4 operacija po bajtu. CG je oko 56 puta ispod nje: po modelu krova (roofline) je ograničen memorijom, a ne računom. Zato smo CG ubrzavali smanjivanjem bajtova i čekanja, a ne računa.

Propusnost memorije laptopa (test STREAM, `./run.sh cg`, `results/Ryzen-7-PRO-6850U/propusnost.csv`):

| Niti | 1 | 2 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: |
| čitanje (GB/s) | 27,2 | 43,3 | 45,7 | 45,4 |
| kopiranje (GB/s) | 15,8 | 27,6 | 30,0 | 29,8 |
| triad (GB/s) | 24,2 | 31,6 | 32,3 | 31,8 |

Jedna nit čita 27,2 GB/s, a sve zajedno najviše 45,7 GB/s, samo 1,68× više. Koliko CG zaista prenese (Jacobi; bajtovi po iteraciji iz koda, puta broj iteracija, podijeljeno vremenom):

| Matrica | MB po iteraciji, Eigen / naš | Eigen GB/s, 1 nit / najbolje | Naš GB/s, 1 nit / 8 niti |
| --- | ---: | ---: | ---: |
| `ecology2` | 232 / 160 | 31,7 / 38,7 (4) | 24,0 / 57,9 |
| `apache2` | 181 / 129 | 31,5 / 40,3 (4) | 19,6 / 47,6 |
| `tmt_sym` | 186 / 134 | 24,3 / 38,9 (4) | 19,4 / 48,0 |
| `G3_circuit` | 365 / 250 | 29,1 / 35,6 (4) | 17,7 / 41,7 |
| `hood` | 167 / 151 | 25,2 / 47,0 (4) | 13,7 / 37,0 |
| `thermal2` | 314 / 226 | 16,0 / 30,0 (8) | 12,8 / 34,9 |

- **Naš CG sa nitima dođe do zida memorije**: 35–58 GB/s sa 8 niti. Na matricama sa 16-bitnim kolonama procjena prelazi STREAM, jer kod prenese manje od procjene, a dio vektora ostane u kešu.
- **Eigenov CG stane prije zida**: sa najboljim brojem niti 30–40 GB/s, jer mu vektorske operacije idu na jednoj niti. Samo na `hood`, gdje množenje nosi skoro sve bajtove, dostiže memoriju (47 GB/s).
- **VTune na i5-1335U** (jedna jezgra, `thermal2`): kad su pogrešna predviđanja nestala, program je 99–100% vremena čitao memoriju punom brzinom jedne jezgre, 23–26 GB/s. Funkcije koje ažuriraju vektore su 65–67% memory bound, a svako njihovo učitavanje čeka u prosjeku 223 takta, prema 15 u množenju, gdje hardver unaprijed učitava matricu. Memory bound je poslije optimizacija porastao, a čekanje se smanjilo: za RCM + IC(0) sa 4,09 na 2,56 ms po iteraciji, jer je vrijeme palo brže od čekanja.
- **Na mašini sa više memorijskih kanala CG skalira dalje**: na serveru AMD EPYC isti kod je sa 8 niti bio 6,55 puta brži od sekvencijalnog, a na i5-1335U, čija jedna jezgra već čita dvije trećine onoga što memorija daje, samo do 1,47 puta.

Direktni solver je suprotan slučaj: isti broj iz faktora koristi mnogo puta, pa računa iz keša. Na `thermal2` CG radi oko 4,5 milijardi operacija u sekundi, a faktorizacija na istoj matrici 109 milijardi.

## Kada CG, a kada direktni solver

CG treba samo matricu i nekoliko vektora, ali broj iteracija raste sa uslovljenošću matrice. Direktni solver ne zavisi od uslovljenosti, ali mu posao i memorija zavise od toga koliko faktor naraste.

- **Profesorove matrice** su male, ali loše uslovljene. CG im treba hiljade do desetine hiljada iteracija, a `pegase_8` ne riješi ni Eigen ni naš CG. Direktni solver ih riješi za nekoliko milisekundi, 56,1× do 395× brže od najboljeg CG-a.
- **Mreže iz SuiteSparse-a** srednje veličine: faktor staje u memoriju (najviše 1,1 GB), a direktni solver ga računa gustim kernelima iz keša. Najbrži CG je ovdje sporiji od našeg direktnog solvera.
- **Generisani grafovi** (`slucajni_graf`, `mreza_cvorista`) nemaju male separatore, pa faktor ima 66 do 124 puta više nenula od matrice, a dobro su uslovljeni. Tu je CG 53 do 95 puta brži od direktnog solvera.
- **Najveća 3D matrica, `Emilia_923`.** Faktor ima 1,65 milijardi nenula: najbrži direktni solver treba 18 GB memorije i 139 s sa 4 niti, a na laptopu sa 16 GB nijedan direktni solver nije mogao ni početi. Naš CG sa Jacobijem ju je na tom laptopu, na jednoj niti, riješio za 115 s sa oko pola gigabajta.

Za 3D mreže je poznato kako rastu (George 1973; Lipton, Rose i Tarjan 1979): kad se mreža udvostruči u svakom smjeru, broj nepoznatih raste 8 puta, posao direktnog solvera 64 puta, a CG-a 16 puta. Za dovoljno velike 3D probleme CG zato mora pobijediti. `./run.sh rast` je to izmjerio na Ryzenu, sa svim jezgrama (`results/Ryzen-7-PRO-6850U/rast.csv`): Poissonova jednačina na kocki sa N³ tačaka, generisana u memoriji.

| Mreža | Nepoznatih | Direktni | Memorija direktnog | Najbrži CG | Memorija CG-a | Direktni : CG |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| 40³ | 64.000 | 253 ms | 0,7 GB | 23,8 ms (blok IC(0)) | 0,1 GB | **10,6×** |
| 60³ | 216.000 | 1,64 s | 2,5 GB | 141 ms (Jacobi) | 0,1 GB | **11,6×** |
| 80³ | 512.000 | 8,41 s* | 5,7 GB | 456 ms (Jacobi) | 0,2 GB | **18,4×** |
| 100³ | 1.000.000 | 34,3 s | 14,0 GB | 1,18 s (blok IC(0)) | 0,7 GB | **29,1×** |
| 120³ | 1.728.000 | 109 s* | 26,5 GB | 2,40 s (blok IC(0)) | 1,2 GB | **45,5×** |
| 200³ | 8.000.000 | ne staje | oko 233 GB | 17,6 s (blok IC(0)) | 5,4 GB | – |

Memorija je vršna memorija procesa, a „ne staje” znači da bi direktni solver trebao više memorije nego što laptop ima. Zvjezdica znači da su se dva prolaza razlikovala više od 10% (80³: 8,41 s i 10,5 s; 120³: 109 s i 131 s); u tabeli je brži prolaz.

- **CG je brži na svim mrežama**, već od 40³, i prednost raste sa veličinom: od 10,6× do 45,5×.
- **Rast prati teoriju**: vrijeme direktnog solvera raste otprilike kao n<sup>2,0</sup>, a CG-a kao n<sup>1,3</sup>, blizu onoga što teorija kaže za posao (n<sup>2</sup> i n<sup>4/3</sup>).
- **Na 200³** (8.000.000 nepoznatih) direktni solver bi trebao oko 233 GB, pa nije mogao ni početi, a CG je sistem riješio za 17,6 s sa 5,4 GB.
- Sa istim Jacobi prekondicionerom je naš CG na ovim mrežama od 60³ naviše 1,56× do 2,19× brži od Eigenovog.


## Direktni solver: rezultati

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

## Direktni solver: paralelizam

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
./run.sh bench --quick    # direktni solveri na profesorovim matricama, oko 1 min
./run.sh ui               # rezultati u browseru, na http://localhost:8008
```

`setup` sve preuzima u folder projekta, pa `sudo` treba samo za prvu liniju. Intel MKL zauzima 1,1 GB. Bez njega i CHOLMOD-a (`./run.sh setup --bez-mkl`) poredi se samo sa Eigenovim vlastitim solverima.

Laptop neka bude na punjaču, a drugi programi zatvoreni. Na WSL2 je `/mnt/c` spor, pa projekat klonirajte u Linux folder, npr. `~/`. WSL2 uzima samo pola memorije računara. Za `Emilia_923` treba oko 33 GB, pa u fajl `.wslconfig` u svom Windows folderu upišite `[wsl2]` i ispod toga npr. `memory=48GB`, i pokrenite `wsl --shutdown`.

### Svaki dio posebno

Svaki dio se pokreće svojom komandom i ne zavisi od ostalih, osim od `setup`. Komanda sama prevede ono što joj treba i upiše rezultat u `results/<mašina>/`, pa se dijelovi mogu raditi bilo kojim redom, i na različitim računarima. Duga mjerenja se mogu prekinuti, a kad se ponovo pokrenu nastavljaju gdje su stala.

| Dio | Komanda | Traje | Rezultat |
| --- | --- | --- | --- |
| testovi, i sa provjerama memorije (ASan i UBSan) | `./run.sh test` | desetak minuta | ispis |
| deset velikih matrica iz SuiteSparse-a | `./run.sh setup --sve` | preuzimanje nekoliko GB | `data/` |
| CG: Eigenov sa Jacobi i IC, naš sa Jacobi, IC(0) i blok IC(0), na 1, 2, 4 i 8 niti, i propusnost memorije | `./run.sh cg` | oko 3 sata | `cg.csv`, `propusnost.csv` |
| CG prema direktnom solveru na 3D mrežama od 40³ do 200³ | `./run.sh rast` | oko pola sata | `rast.csv` |
| isto, i mreže 150³ i 250³ (treba 48 GB memorije) | `./run.sh rast --sve` | oko sat i po | `rast.csv` |
| direktni solveri: svi Eigenovi i naš, na svim matricama | `./run.sh mjerenje` | nekoliko sati | `poredjenje.csv` |
| nezavisna provjera direktnog solvera, u kratkom programu | `./run.sh provjera ldoor 6` | par minuta | ispis |
| tabele iz sačuvanih mjerenja | `./run.sh rezultati` | sekunde | ispis |
| slike matrica i snimci rada niti za stranicu | `./run.sh prikaz` | | `prikaz/` |
| stranica sa svim rezultatima | `./run.sh ui` | | http://localhost:8008 |
| stranica kao jedan fajl, bez servera | `./run.sh ui --izvoz prikaz.html` | sekunde | `prikaz.html` |
| stan koji naš solver grije uživo | `./run.sh grijanje` | | browser |

Za samo jednu matricu, jedan solver ili jedan broj niti služi `./run.sh bench`:

```bash
./run.sh bench --cg --matrices thermal2 --solvers ours-cg,eigen-cg --threads 1,4          # CG sa Jacobijem, naš i Eigenov
./run.sh bench --cg --matrices hood --solvers ours-cg-ic0,ours-cg-bj,eigen-cg-ic --threads 4  # prekondicioneri
./run.sh bench --matrices pegase_2 --solvers ours-cholesky,eigen-cholmod --threads 1,2      # direktni
./run.sh bench --matrices poisson3d:60 --solvers ours-cholesky --threads 8                   # generisana 3D mreža 60³
```

CG solveri su `eigen-cg`, `eigen-cg-ic`, `ours-cg` (Jacobi), `ours-cg-ic0` (RCM + IC(0)) i `ours-cg-bj` (blok IC(0)), a direktni `ours-cholesky` i Eigenovi `eigen-simplicial`, `eigen-ldlt`, `eigen-cholmod` i `eigen-pardiso`, sa varijantama koje ispisuje `./run.sh bench --help`. Sa `--cg` rezultat ide u `cg.csv`, inače u `poredjenje.csv`, a `--out FAJL` ga upisuje u drugi fajl. Pojedinačne CG metode, sa svim formatima i prekondicionerima i sa VTune profilima, opisuje [`docs/cg-komande.md`](docs/cg-komande.md).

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

**CG.** Vrijeme je od matrice u memoriji do rješenja, zajedno sa pravljenjem prekondicionera, dok relativni rezidual `‖b − A·x‖ / ‖b‖` ne padne ispod 10⁻¹⁰, a najviše 2n iteracija. Na jednoj niti naš CG koristi sekvencijalni kod, a na više niti OpenMP kod. Eigenov `ConjugateGradient` radi sa `Lower|Upper` i matricom po redovima, jer jedino tako dijeli množenje nitima.

**Direktni solveri.** Svako mjerenje je cijelo rješavanje: **analiza** (redoslijed eliminacije i struktura faktora), **faktorizacija** (`A = L·Lᴴ`) i **rješavanje** dva trouglasta sistema. Kolona `odnos` kaže koliko je puta naš solver brži od najbržeg Eigenovog sa najviše toliko niti. Broj ispod 1 znači da je sporiji.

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

Rezultati se spremaju u `results/<mašina>/poredjenje.csv` (direktni), `cg.csv` (CG) i `rast.csv` (3D mreže), jedan red po ponavljanju, zajedno sa procesorom, verzijama i commitom.

## Stranica

`./run.sh ui` otvara prikaz svih matrica i rezultata. Sačuvani rezultati se vide i na Windowsu, bez kompajliranja: `python ui/server.py`.

- **CG**: Eigenov i naš CG na 1–8 niti, vrijeme i propusnost memorije prema STREAM-u za svaku matricu, svi prekondicioneri, CG prema direktnom solveru i, kad postoji `rast.csv`, rast na 3D mrežama.
- **Matrice**: sve o jednoj matrici. Ubrzanje i efikasnost po nitima i fazama, snimak rada niti, na šta niti troše vrijeme, izgled matrice prije i poslije uređivanja, njen faktor `L`, redoslijedi i poređenje sa drugim solverima.
- **Rezultati**: sve matrice u jednoj tabeli koja se može sortirati, i ubrzanje prema količini posla.
- **Metoda**: koraci direktnog solvera i njihova podjela na niti, i animacija eliminacije na maloj mreži.
- **Primjena**: stan koji naš solver grije uživo. Bez kompajliranog programa vrti se snimak.
- **Mjerenje**: dodavanje svoje matrice i mjerenje na ovom računaru.

Svaki prikaz ima svoju adresu, npr. `http://localhost:8008/#matrice/hood`.

## Folderi

| Folder | Sadržaj |
| --- | --- |
| `src/solvers/`, `src/backends/`, `src/precond/`, `src/formats/` | CG: iteracija, sekvencijalni i OpenMP kerneli, prekondicioneri, formati i prenumerisanje |
| `src/cholesky/` | direktni solver: uređivanje, analiza, faktorizacija |
| `include/ssolve/` | javni interfejs. Počnite od `cg.hpp` i `cholesky.hpp` |
| `apps/`, `bench/` | programi i mjerenja, uključujući sve što poziva Eigen |
| `scripts/`, `ui/`, `run.sh` | poređenje, stranica i komande |
| `tests/` | testovi |
| `results/` | sačuvana mjerenja, po mašinama |

## Dokumenti

- [Završni izvještaj CPU faze](docs/Zavrsni_izvjestaj_P08.pdf): od zadatka do zaključaka, sa rastavljanjem razlike prema Eigenu i analizom memorije
- [Kako rade naši solveri](docs/kako-radi.md): ideja, koraci i šta je paralelno
- [Literatura](docs/literatura.md): radovi po kojima je pisan kod i korištene biblioteke
- [CG solver: komande i mjerenja](docs/cg-komande.md): pojedinačne CG metode, formati i prekondicioneri, sa VTune profilima
- Raniji izvještaji: [solver i optimizacije](docs/Paralelni%20solver%20rijetkih%20linearnih%20sistema%20Tim%201.pdf), [OpenMP](docs/Izvjestaj_OpenMP_6_12.pdf) i [mjerenja na AMD EPYC-u](results/OpenMP_AMD/OpenMP_mjerenja.pdf)

Stari fajlovi koji nisu potrebni za ponavljanje rezultata (izvozi profilera, rješenja, stari planovi) su pod oznakom [`prije-ciscenja`](https://github.com/mkaya95/PRS_Sparse_Linear_Systems_Solver/tree/prije-ciscenja).
