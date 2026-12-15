# Vodič za prezentaciju: paralelizacija sa OpenMP-om

Ovaj vodič služi za prezentovanje faze paralelizacije: šta je urađeno, kako je urađeno i kakvi su rezultati. Prati ga slajd po slajd: za svaki slajd piše šta reći, šta pokazati i koje brojeve navesti. Na kraju su pitanja koja profesor može postaviti, komande za demo i mogući plan za dalje.

Detalji: [kako rade solveri](kako-radi.md) (kako smo odlučili) i [rezultati](results/openmp-i5-1335U-linux.md) (sva mjerenja, na engleskom). Sirovi podaci: `results/i5-1335U-linux/parallel/`. VTune izvještaji su u [starijoj verziji repozitorija](https://github.com/mkaya95/PRS_Sparse_Linear_Systems_Solver/tree/prije-ciscenja/results/i5-1335U-linux/vtune-methods/parallel).

Sva mjerenja: laptop sa i5-1335U (2 performansne jezgre sa po 2 niti, 8 efikasnih jezgri), Ubuntu 24.04, GCC 13.3, na struji. Glavna matrica `thermal2` (1.228.045 redova, 8.580.313 nenultih elemenata), plus pet manjih za provjeru tačnosti.

## Poruka u jednoj rečenici

Paralelizovali smo cijeli solver. Ubrzanje je ograničeno memorijom laptopa (najviše 1,48 puta), i do tog stropa smo došli na 96%. Rezultat je bit za bit isti sa bilo kojim brojem niti, i i dalje smo znatno brži od Eigena.

## Tok prezentacije

### Slajd 1: Šta je profesor tražio i šta smo uradili

**Reći:** Poslije VTune profiliranja profesor je odobrio rezultate i rekao da krenemo sa paralelizacijom. Prvo smo napravili plan na osnovu najboljih biblioteka i mjerenja. Onda smo implementirali, izmjerili i provjerili da li smo udarili u strop.

**Pokazati:** tabelu ispod.

| Pitanje | Odgovor |
| --- | --- |
| Šta je paralelizovano? | Množenje matrice i vektora, sve vektorske operacije i, u novim metodama, i prekondicioner. |
| Koliko je brže? | Po iteraciji 1,13 do 1,47 puta. Najbolja paralelna metoda je 1,13 do 1,29 puta brža od najbolje sekvencijalne, na svih 6 matrica. |
| Zašto ne 10 puta? | Memorija. Jedna jezgra već čita 25 GB/s, cijeli čip najviše 37,5 GB/s: strop od 1,48 puta. |
| Brži od Eigena? | Da. Uz isti broj niti, Jacobi 1,7 do 1,9 puta (na `hood` 1,18), nepotpuni Cholesky 2,4 do 7 puta. |
| Zavisi li rezultat od broja niti? | Ne. Bit za bit isto sa 1, 2, 3, 10 ili 11 niti. |

### Slajd 2: Kako to rade najbolje biblioteke

**Reći:** Prije pisanja koda pogledali smo Eigen, HPCG, PETSc, hypre, Kokkos (Trilinos), Intel MKL i Ginkgo. Lake dijelove svi rade isto: množenje matrice i vektora i vektorske operacije se podijele po redovima. Razlikuju se samo kod prekondicionera (Gauss-Seidel, nepotpuni Cholesky), gdje red *i* treba rezultat reda *i − 1*.

**Pokazati:** četiri pristupa i zašto smo izabrali blok-Jacobi.

| Pristup | Ko ga koristi | Naša odluka |
| --- | --- | --- |
| Nivoi (level scheduling) | Kokkos, MKL | Ne: `thermal2` ima 1.239 nivoa, poslije RCM-a 7.391. Barijera između nivoa traje 1,4 do 5 µs, pa bi samo čekanje trajalo 3,5 do 12 ms, a cijela iteracija 17 ms. |
| Bojenje grafa (multicolor, ABMC) | HPCG, Kokkos | Ne: razbacuje redove po memoriji i udara u isti strop. |
| **Blok-Jacobi** | **PETSc (podrazumijevani), hypre** | **Da:** blokovi rade nezavisno, bez čekanja, a unutar bloka ostaju svi trikovi iz sekvencijalne optimizacije. Cijena: malo više iteracija. |
| Približno rješavanje (ParIC) | Ginkgo | Ne: čita faktor više puta, a memorija je već usko grlo. |

**Ključna poruka:** odluku smo donijeli na osnovu mjerenja (broj nivoa, cijena barijere), ne napamet.

### Slajd 3: Šta smo napravili

**Reći:** Dvije vrste paralelnih metoda.

- **Tačne** (`cg_sgs`, `cg_ic`, `cg_ic_fixed`, `cg_ic0`, `cg_ic0_rcm` sa `--threads N`): paralelno je sve osim prekondicionera. Prekondicioner je isti, pa je i broj iteracija isti, i poređenje sa Eigenom ostaje važeće.
- **Blok-Jacobi** (nove metode `cg_sgs_bj`, `cg_ic_fixed_bj`, `cg_ic0_bj`, `cg_ic0_rcm_bj`): paralelno je sve, ali treba nešto više iteracija.
- Za pošteno poređenje: `eigen_e1_omp` i `eigen_e4_omp`, Eigen sa svojim OpenMP-om, uz isti broj niti.

Svaka metoda i dalje ima svoj izvršni fajl (kao što je profesor tražio za VTune). Bez `--threads` svaka radi tačno stari sekvencijalni kod, pa je poređenje prije/poslije isti program.

### Slajd 4: Kako je urađeno (tehnički, jednostavno)

**Reći:**

1. **Redovi se dijele na komade.** Oko 150 komada za `thermal2`, svaki sa jednakim poslom (nenulti elementi plus redovi). Komadi zavise samo od matrice, ne od broja niti.
2. **Niti uzimaju komade dinamički.** Ko završi ranije, uzme sljedeći. To je 9 do 19% brže od statičke podjele, jer su E-jezgre sporije od P-jezgri.
3. **Zbirovi se sabiraju uvijek istim redom.** Svaki komad ima svoj zbir, a zbirovi se saberu redom komada. Zato je rezultat bit za bit isti sa bilo kojim brojem niti. Ovo je bitno: na `thermal2` je samo zaokruživanje već jednom pomjerilo broj iteracija za trećinu (1.133 naspram 1.524, iz prošle prezentacije).
4. **Kernel jednog reda je isti kao sekvencijalni** (maskirani AVX2 red), pa nema grananja ni u paralelnoj verziji.
5. **Blok-Jacobi:** blok redova dobije svoj faktor svog dijagonalnog bloka; veze sa drugim blokovima se izostave. Broj blokova = broj niti.

### Slajd 5: Strop memorije (najvažniji slajd)

**Reći:** Izmjerili smo propusnost memorije (STREAM) za svaki raspored niti.

| Niti | Gdje | Čitanje (GB/s) |
| ---: | --- | ---: |
| 1 | jedna P-jezgra | 25,3 |
| 2 | dvije P-jezgre | 36,6 |
| 8 | samo E-jezgre | 36,8 |
| 11 | sve | 37,5 |

**Dvije jezgre već izvuku 97% memorije.** Svaka iteracija mora pročitati cijelu matricu (oko 100 MB). Zato je najveće moguće ubrzanje 37,5 / 25,3 = **1,48 puta**, ma koliko niti bilo.

**Slika za publiku:** 10 radnika nosi vreće kroz jedna vrata. Dva radnika već zakrče vrata, ostalih osam čeka u redu. Na serveru sa više memorijskih kanala vrata su šira, i isti kod bi se ubrzavao dalje.

### Slajd 6: Ubrzanje po iteraciji

**Pokazati:** sliku `docs/results/openmp-i5-1335U-linux/speedup-per-iteration.png` i tabelu.

| Metoda | Sekvencijalno (ms) | Paralelno (ms) | Ubrzanje |
| --- | ---: | ---: | ---: |
| `cg_jacobi` | 8,95 | 6,51 | 1,38× |
| `cg_sell_jacobi` | 8,57 | 6,55 | 1,31× |
| `cg_sgs` (tačan) | 17,27 | 14,79 | 1,17× |
| `cg_ic0` (tačan) | 17,32 | 14,93 | 1,16× |
| `cg_ic0_rcm` (tačan) | 13,67 | 12,12 | 1,13× |
| `cg_sgs_bj` | 17,32 | 11,94 | 1,45× |
| `cg_ic0_bj` | 17,59 | 11,93 | 1,47× |
| `cg_ic0_rcm_bj` | 13,77 | 10,57 | 1,30× |
| Eigen E1 (njegov OpenMP) | 15,64 | 10,78 | 1,45× |
| Eigen E4 (njegov OpenMP) | 36,72 | 31,85 | 1,15× |

**Reći:**

- **Jacobi je na 93% stropa.** Bolje se ne može na ovom računaru.
- **Tačne metode su 1,16 puta brže**, tačno koliko predviđa Amdahlov zakon. Prekondicioner (oko 55% vremena) ostaje sekvencijalan, pa je najviše 1 / (0,55 + 0,45 / 1,48) ≈ 1,17. Predvidjeli smo to u planu prije implementacije.
- **Blok-Jacobi je 1,45 do 1,47 puta brži po iteraciji**, skoro na stropu, jer je sve paralelno.
- **Eigen** paralelizuje samo množenje matrice i vektora: Jacobi 1,45 puta, ali kreće od sporijeg (15,6 ms naspram naših 8,95). Nepotpuni Cholesky samo 1,15 puta.

### Slajd 7: Cijena blok-Jacobija i zamka sa brojem iteracija

**Reći:** Kad izostavimo veze između blokova, prekondicioner je malo slabiji. Iteracije do reziduala 10⁻⁷, IC(0) na `thermal2`:

| Redoslijed | Blokova | Izostavljeno veza | Iteracija | Više |
| --- | ---: | ---: | ---: | ---: |
| RCM | 1 (tačan) | 0% | 220 | |
| RCM | 2 | 0,03% | 247 | +12% |
| RCM | 8 | 0,23% | 246 | +12% |
| RCM | 32 | 0,99% | 286 | +30% |
| prirodni | 1 (tačan) | 0% | 328 | |
| prirodni | 8 | 11,2% | 477 | +45% |

RCM pomaže jer od mreže pravi „kriške" koje dodiruju samo susjedne kriške.

**Zamka koju smo našli (dobro je pokazati):** na `thermal2` se rezidual stotinama iteracija vrti tik iznad 10⁻⁸. Sa 8 blokova CG je prešao liniju u 665. iteraciji, a tačan prekondicioner tek u 751., pa izgleda kao da je blok-Jacobi bolji. Nije: na 10⁻⁷ i 10⁻⁹ uvijek treba više iteracija. Zato brojimo iteracije na više pragova (`scripts/iterations_at.py`), a ne samo na 10⁻⁸.

### Slajd 8: Ukupno vrijeme na šest matrica

**Pokazati:** najbrža sekvencijalna naspram najbrže paralelne metode, do 10⁻⁹, 3 niti.

| Matrica | Najbrža sekvencijalna | Najbrža paralelna | Ubrzanje |
| --- | --- | --- | ---: |
| ecology2 | IC fixed, 8,1 s | IC fixed blok-Jacobi, 6,9 s | 1,18× |
| apache2 | IC fixed, 2,75 s | IC fixed blok-Jacobi, 2,41 s | 1,14× |
| tmt_sym | IC fixed, 4,24 s | IC fixed tačan, 3,29 s | 1,29× |
| G3_circuit | IC(0), 5,79 s | IC(0) tačan, 5,11 s | 1,13× |
| thermal2 | IC(0)+RCM, 14,81 s | IC(0)+RCM tačan, 13,06 s | 1,13× |
| hood | IC(0)+RCM, 2,02 s | IC(0)+RCM tačan, 1,76 s | 1,15× |

**Reći:** Svih 108 rješavanja je konvergiralo, i pravi rezidual je ispod tolerancije u svakom. Na ovom laptopu nijedan pristup ne pobjeđuje svuda: blok-Jacobi ima brže iteracije, ali ih treba više. Na računaru sa više memorije blok-Jacobi bi jasno pobijedio, jer tačan pristup ne može preko 1,17 puta ni na jednom računaru.

### Slajd 9: VTune za paralelne metode

**Pokazati:** tabelu. VTune rezultati za GUI su u `~/p08/vtune-methods/parallel/` (otvoriti sa **Open Result…**; histogram je u Hotspots → Summary → Effective CPU Utilization Histogram).

| Profil | ms po iteraciji | Zauzetih logičkih CPU (od 12) | CPI | Memory bound | Propusnost (GB/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cg_jacobi` sekvencijalno | 9,01 | 1,0 | 0,59 | 39,4% | 24,4 |
| `cg_jacobi`, 3 niti | 6,59 | 2,93 | 0,84 | 42,5% | **32,8** |
| `cg_jacobi`, 11 niti | 7,30 | **9,55** | 2,02 | 65,1% | 33,1 |
| `cg_ic0_rcm` tačan, 3 niti | 12,01 | 1,76 | 0,60 | 29,3% | 30,2 |
| `cg_ic0_rcm_bj`, 11 niti | 10,81 | **9,93** | 1,92 | 64,1% | **34,0** |

**Reći:**

- **Histogram iskorištenosti jezgri se pomjerio udesno**, kako je profesor tražio: sa 1 na 9,5 do 9,9 od 12. Kod tačne metode samo 1,76 od 3, jer ostale niti čekaju sekvencijalni prekondicioner: Amdahl vidljiv u VTune-u.
- **VTune kaže da je program 99,8 do 100% vremena ograničen propusnošću memorije.** To je dokaz da je strop memorija, a ne naš kod.
- **Niti skoro ne čekaju jedna drugu:** vrijeme u barijerama je ispod 0,4%.
- **CPI i memory bound rastu sa brojem niti, i to je očekivano.** 11 niti dijeli istu memoriju koju 3 niti već potroše, pa svaka instrukcija čeka duže. Posla nije više, samo je čekanje raspoređeno na više jezgri.

### Slajd 10: Jesmo li udarili u strop?

**Reći:** Napravili smo alat `roofline` koji broji koliko bajtova svaka operacija mora prevesti i poredi to sa onim što memorija može dati.

- **Da.** Jacobi iteracija preveze 211 MB za 6,41 ms, to jest **32,9 GB/s, 96% onoga što memorija može** (VTune: 32,8 GB/s).
- Kuda idu bajtovi: vektori 56%, vrijednosti matrice 28%, indeksi kolona 14%.
- Pošto je memorija puna, brže se može samo ako prevezemo **manje bajtova**. Uradili smo dvije takve promjene, obje bez promjene ijednog bita rezultata:
  1. **Pisanje mimo keša** (streaming stores) za rezultat množenja matrice i vektora: procesor inače prije pisanja pročita red keša, što je suvišan prolaz kroz vektor. 2 do 3,4% brže sa više niti (sa jednom niti sporije, pa se tad ne koristi).
  2. **Kolone kao 16-bitni pomak od reda** umjesto 32-bitnog broja (DA-CSR, rad 04 iz naše liste): pola bajtova za kolone. Poslije RCM-a važi za svih 6 matrica. 2 do 4,4% brže za RCM metode.

Brojke na slajdovima 6 do 9 su izmjerene prije ove dvije promjene; s njima su paralelne metode još 2 do 4% brže po iteraciji.

### Slajd 11: Šta smo naučili o ovom procesoru

- **Dinamička podjela posla je 9 do 19% brža od statičke**, zbog sporijih E-jezgri.
- **Više niti nije uvijek bolje.** Jacobi je najbrži na 3 niti (P-jezgre). Sa svih 11 je sporiji (6,5 naspram 7,0 ms): E-jezgre se takmiče za istu memoriju, a na procesoru od 15 W uzimaju struju P-jezgrama.
- **Sekvencijalni dio mora raditi na P-jezgri.** Tačne metode samo na E-jezgrama su sporije nego sekvencijalno (21,8 naspram 17,3 ms), jer prekondicioner tada radi na 3,4 GHz umjesto 4,6 GHz.

### Slajd 12: Zaključak i dalje

- Paralelizovano sve, uz plan zasnovan na bibliotekama i mjerenjima.
- Došli smo do 96% stropa memorije ovog laptopa; više niti ne može pomoći.
- Rezultat je reproducibilan bit za bit, testiran na 1 do 12 niti, sa sanitizerima.
- Dalje (vidi „Mogući budući plan" ispod): još manje bajtova, i mjerenje na računaru sa bržom memorijom.

## Pitanja i odgovori

**Zašto je ubrzanje tako malo kad imate 12 niti?**
Zato što čekamo memoriju, a ne procesor. Dvije jezgre već izvuku 97% propusnosti (slajd 5), a iteracija koristi 96% onoga što memorija može (slajd 10). To je fizika laptopa, ne greška u kodu. Eigenov paralelni kod udara u isti strop.

**Zašto niste paralelizovali Gauss-Seidel/Cholesky tačno?**
`thermal2` ima 1.239 nivoa zavisnosti, a svaki nivo traži da sve niti sačekaju jedna drugu. To čekanje bi trajalo skoro koliko cijela iteracija (slajd 2). Biblioteke koje to rade (MKL, Kokkos) imaju isti problem na ovakvim matricama.

**Da li blok-Jacobi kvari tačnost?**
Ne. Tačnost određuje kriterij zaustavljanja (‖r‖ < tol · ‖b‖), a pravi rezidual se na kraju provjerava sa originalnom matricom. Blok-Jacobi mijenja samo koliko iteracija treba do cilja.

**Zašto je blok-Jacobi ponekad brži, a ponekad sporiji?**
Brže iteracije (1,2 do 1,25 puta u odnosu na tačnu paralelnu metodu) naspram više iteracija (5 do 110%, zavisno od matrice). Na `apache2` i `hood` blokovi presijeku mnogo veza; na `ecology2` malo.

**Koliko blokova?**
Onoliko koliko ima niti. Manje blokova znači manje izostavljenih veza, a sa dinamičkom podjelom jedan blok po niti je dovoljan.

**Kako znate da paralelni kod računa tačno?**
Testovi porede paralelni i sekvencijalni kod za svaku operaciju, na 1, 2, 3, 5 i 12 niti, za matrice od 1 do 27.000 redova, uključujući rubne slučajeve (prazna matrica, više niti nego redova, jedan jako dug red, neporavnati vektori). Elementi moraju biti potpuno isti, a zbirovi bit za bit isti za svaki broj niti. Sve prolazi i sa AddressSanitizer-om i UBSan-om, koji su usput uhvatili dvije stvarne greške (neporavnat izlazni vektor i čitanje iza kraja niza), obje ispravljene.

**Da li CPI 2,0 znači da je kod lošiji?**
Ne. Sa 11 niti svaka instrukcija duže čeka memoriju koju dijeli sa ostalim nitima. Ukupno vrijeme je isto ili bolje; CPI raste jer se isto čekanje vidi na više jezgri.

**Šta bi bilo na serveru?**
Server ima 4 do 12 memorijskih kanala umjesto 2, pa je strop više puta viši. Tačne metode i tamo ostaju ispod ~1,17 puta (Amdahl), a blok-Jacobi bi se ubrzavao skoro sa brojem jezgri, dok ne udari u novi strop.

## Demo (ako ima vremena)

```bash
export PATH=$HOME/.local/share/p08-tools/bin:$PATH
cmake --build build/release
python3 scripts/thread_sweep.py placements                          # P- i E-jezgre ovog laptopa
build/release/methods/cg_jacobi --matrix ~/p08/data/thermal2.mtx --maxit 300                 # sekvencijalno
OMP_PLACES="{0},{1},{3}" OMP_PROC_BIND=close \
    build/release/methods/cg_jacobi --matrix ~/p08/data/thermal2.mtx --maxit 300 --threads 3  # paralelno
OMP_PLACES="{0},{1},{3}" OMP_PROC_BIND=close taskset -c 0,1,3 \
    build/release/roofline --matrix ~/p08/data/thermal2.mtx --threads 3                       # strop
```

Pokazati: isti rezidual u oba pokretanja (bit za bit), vrijeme po iteraciji 9,0 → 6,4 ms, i u `roofline` ispisu da je iteracija blizu brzine čitanja memorije. Napomena: na ovom računaru je logički CPU 2 bio van dozvoljenih CPU-a ljuske; ako ga vaša ljuska vidi, `{0},{2}` su dvije P-jezgre.

## Mogući budući plan

Ništa od ovoga nije urađeno; to su procjene, ako bude vremena ili ako profesor pita šta dalje. Sve ide na isto: na ovom laptopu brže se može samo uz manje bajtova po iteraciji.

| Ideja | Procjena | Napomena |
| --- | --- | --- |
| 16-bitni pomaci kolona i u prekondicioneru (RCM metode) | ~4% | Treba prepraviti blokovski kernel i „nulti" slot za dopunu. |
| Spojiti ažuriranje smjera p = r + βp sa množenjem matrice (q = A r + β q) | ~4% za Jacobi | Mijenja zaokruživanje, pa se broj iteracija pomjeri; treba provjeriti stabilnost. |
| Čitati Jacobijeve težine samo blizu konvergencije | ~4% za Jacobi | Kriterij zaustavljanja tada treba granice iz najmanje i najveće težine. |
| s-step CG / matrix powers (rad 16) | matrica se čita jednom za više iteracija | Drugi algoritam, sa svojim problemima stabilnosti. |
| ABMC bojenje (rad 15) | ? | Ima smisla tek na računaru sa više memorije. |
| Mjerenje na serveru ili desktopu sa više memorijskih kanala | strop više puta viši | Pokazalo bi gdje blok-Jacobi stvarno pobjeđuje. |

Prve tri zajedno mogle bi dati još oko 10%, poslije čega ostaju samo vektori i sama matrica.
