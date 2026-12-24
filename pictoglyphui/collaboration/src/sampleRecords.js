const scripts = {
    EG: ['egyptian-hieroglyphic', 'Egyptian hieroglyphic', 'Egyptian'],
    LB: ['linear-b', 'Linear B', 'Mycenaean Greek'],
    CU: ['cuneiform', 'Cuneiform', 'Sumerian'],
    PH: ['phoenician', 'Phoenician', 'Phoenician']
};

const sites = {
    Thebes: ['Upper Egypt', 25.72, 32.61],
    Abydos: ['Upper Egypt', 26.18, 31.92],
    Memphis: ['Lower Egypt', 29.85, 31.25],
    Aswan: ['Upper Egypt', 24.09, 32.9],
    Knossos: ['Crete', 35.3, 25.16],
    Pylos: ['Peloponnese', 37.03, 21.7],
    Mycenae: ['Peloponnese', 37.73, 22.76],
    Uruk: ['Mesopotamia', 31.32, 45.64],
    Nippur: ['Mesopotamia', 32.13, 45.23],
    Ur: ['Mesopotamia', 30.96, 46.1],
    Byblos: ['Levant', 34.12, 35.65],
    Tyre: ['Levant', 33.27, 35.2],
    Sidon: ['Levant', 33.56, 35.37]
};

const specimens = [
    ['EG-01', 'Falcon', 'Thebes', -1490, -1430, null, 'Relief'],
    ['LB-01', 'Deer', 'Knossos', -1400, -1350, 'Clay', 'Tablet'],
    ['CU-01', 'Star · AN', 'Uruk', -2250, -2150, null, 'Tablet'],
    ['EG-02', 'Eye of Horus', 'Abydos', -1320, -1280, 'Faience', 'Amulet'],
    ['PH-01', 'Alf', 'Byblos', -970, -900, 'Limestone', 'Stele'],
    ['EG-03', 'Scarab', 'Memphis', -1590, -1510, 'Faience', 'Seal'],
    ['CU-02', 'Lugal', 'Nippur', -2070, -2020, 'Clay', 'Tablet'],
    ['LB-02', 'Wheat', 'Pylos', -1250, -1200, 'Clay', 'Tablet'],
    ['EG-04', 'Ankh', 'Aswan', -1470, -1420, 'Granite', 'Stele'],
    ['CU-03', 'Ki', 'Ur', -2130, -2060, 'Clay', 'Tablet'],
    ['PH-02', 'Mem', 'Tyre', -780, -710, null, 'Seal'],
    ['EG-05', 'Owl', 'Thebes', -1460, -1400, 'Limestone', 'Relief'],
    ['LB-03', 'Olive', 'Knossos', -1450, -1380, 'Clay', 'Tablet'],
    ['CU-04', 'Ud', 'Uruk', -2400, -2300, 'Limestone', 'Stele'],
    ['EG-06', 'Lotus', 'Abydos', -1930, -1890, 'Limestone', 'Relief'],
    ['PH-03', 'Tet', 'Sidon', -510, -400, 'Limestone', 'Stele'],
    ['CU-05', 'Kur', 'Ur', -2180, -2110, 'Clay', 'Tablet'],
    ['LB-04', 'Vessel', 'Mycenae', -1280, -1230, null, 'Tablet'],
    ['EG-07', 'Eye', 'Thebes', -1470, -1420, 'Papyrus', 'Manuscript'],
    ['CU-06', 'A', 'Nippur', -2070, -2020, 'Clay', 'Tablet'],
    ['EG-08', 'Lion', 'Memphis', -1520, -1440, 'Granite', 'Relief'],
    ['PH-04', 'Shin', 'Byblos', -950, -870, 'Bronze', 'Bowl'],
    ['LB-05', 'Barley', 'Pylos', -1240, -1200, 'Clay', 'Tablet'],
    ['CU-07', 'Three stars', 'Uruk', -2240, -2170, 'Clay', 'Tablet']
];

export const sampleRecords = specimens.map(([symbolCode,title,site,dateFrom,dateTo,material,objectType], index) => {
    const [scriptKey,scriptName,languageName] = scripts[symbolCode.slice(0,2)];
    const [region,lat,lon] = sites[site];
    const id = index + 1;
    const sourceCitation = 'Fictional field register · plate ' + symbolCode;
    const values = {title, material, object_type:objectType, site, region, date_from:dateFrom, date_to:dateTo};
    const metadataAssertions = Object.entries(values).map(([field,value]) => ({
        field, value, status:value == null ? 'UNKNOWN' : 'SOURCE_RECORDED',
        evidence:value == null ? 'Missing from the fictional register' : sourceCitation
    }));
    return {
        id, symbolCode, title, scriptKey, scriptName, languageName, site, region, lat, lon, dateFrom, dateTo, material,
        sourceObservationId:100+id, sourceRevision:1, releaseId:1, releaseKey:'fictional-demonstration',
        hasImage:true, sourceCitation, metadataAssertions, sourceSha256:'Not applicable', cropSha256:'Not applicable',
        rightsEvidence:'Illustration from a Noto typeface (SIL OFL 1.1). All object details are fictional.'
    };
});
