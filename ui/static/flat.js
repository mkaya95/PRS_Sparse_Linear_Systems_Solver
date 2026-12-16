// The flat of the tab Grijanje, in metres from the top left corner. Pure JSON after the "=", because
// scripts/record_heat.py reads it too.
const FLAT = {
  "width": 12.0, "height": 9.6, "cell": 0.025,
  "shell": [[0.5, 0.5, 11.0, 8.6]], "inside": [[0.8, 0.8, 10.4, 8.0]],
  "walls": [[0.8, 4.4, 10.4, 0.125], [6.2, 0.8, 0.125, 3.6], [4.2, 4.525, 0.125, 4.275], [4.325, 5.725, 6.875, 0.125],
    [6.6, 5.85, 0.125, 2.95]],
  "rooms": [
    {"name": "Dnevni boravak", "area": [0.8, 0.8, 5.4, 3.6]},
    {"name": "Spavaća soba", "area": [6.325, 0.8, 4.875, 3.6]},
    {"name": "Kuhinja", "area": [0.8, 4.525, 3.4, 4.275]},
    {"name": "Hodnik", "area": [4.325, 4.525, 6.875, 1.2]},
    {"name": "Kupatilo", "area": [4.325, 5.85, 2.275, 2.95]},
    {"name": "Dječija soba", "area": [6.725, 5.85, 4.475, 2.95]}
  ],
  "openings": [
    {"id": "dnevni-prozor", "name": "Prozor u dnevnom boravku", "kind": "window", "open": false, "area": [2.2, 0.5, 2.4, 0.3]},
    {"id": "spavaca-prozor", "name": "Prozor u spavaćoj sobi", "kind": "window", "open": false, "area": [8.0, 0.5, 1.6, 0.3]},
    {"id": "kuhinja-prozor", "name": "Prozor u kuhinji", "kind": "window", "open": false, "area": [0.5, 6.1, 0.3, 1.2]},
    {"id": "kupatilo-prozor", "name": "Prozor u kupatilu", "kind": "window", "open": false, "area": [5.1, 8.8, 0.7, 0.3]},
    {"id": "djecija-prozor", "name": "Prozor u dječijoj sobi", "kind": "window", "open": false, "area": [8.2, 8.8, 1.6, 0.3]},
    {"id": "prolaz", "name": "Vrata između dnevnog boravka i kuhinje", "kind": "door", "open": true, "area": [1.8, 4.4, 1.1, 0.125]},
    {"id": "dnevni-vrata", "name": "Vrata dnevnog boravka", "kind": "door", "open": true, "area": [5.0, 4.4, 0.9, 0.125]},
    {"id": "spavaca-vrata", "name": "Vrata spavaće sobe", "kind": "door", "open": false, "area": [8.2, 4.4, 0.9, 0.125]},
    {"id": "kuhinja-vrata", "name": "Vrata kuhinje", "kind": "door", "open": false, "area": [4.2, 4.675, 0.125, 0.9]},
    {"id": "kupatilo-vrata", "name": "Vrata kupatila", "kind": "door", "open": false, "area": [5.0, 5.725, 0.9, 0.125]},
    {"id": "djecija-vrata", "name": "Vrata dječije sobe", "kind": "door", "open": false, "area": [8.2, 5.725, 0.9, 0.125]}
  ],
  "heaters": [
    {"name": "Grijalica u dnevnom boravku", "x": 2.8, "y": 0.875, "width": 1.2, "height": 0.125, "watts": 1800},
    {"name": "Grijalica u spavaćoj sobi", "x": 8.3, "y": 0.875, "width": 1.0, "height": 0.125, "watts": 1200},
    {"name": "Grijalica u kuhinji", "x": 0.875, "y": 6.2, "width": 0.125, "height": 1.0, "watts": 1200},
    {"name": "Grijalica u kupatilu", "x": 4.4, "y": 7.2, "width": 0.125, "height": 0.6, "watts": 600},
    {"name": "Grijalica u dječijoj sobi", "x": 8.5, "y": 8.6, "width": 1.0, "height": 0.125, "watts": 1200}
  ],
  "outer_wall": {"bare": 0.45, "insulated": 0.1},
  "climate": {"outside": -5, "target": 21}, "start": 10
};
