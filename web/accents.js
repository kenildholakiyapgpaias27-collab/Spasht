// Accent list built into the page, so it shows even while the server is asleep or unreachable.
// The live list from the server (/api/accents) replaces it when the server answers.
// Regenerate after changing spasht/accents.py:  python -m spasht.api --write-accents web/accents.js
window.SPASHT_ACCENTS = {
 "quick": [
  {
   "id": "us",
   "name": "American",
   "region": "North America"
  },
  {
   "id": "uk",
   "name": "British (RP)",
   "region": "British Isles"
  },
  {
   "id": "ie",
   "name": "Irish",
   "region": "British Isles"
  },
  {
   "id": "au",
   "name": "Australian",
   "region": "Oceania"
  },
  {
   "id": "za",
   "name": "South African",
   "region": "Africa"
  },
  {
   "id": "in",
   "name": "Indian",
   "region": "South Asia"
  }
 ],
 "more": [
  {
   "id": "ref:us-general",
   "name": "American (General US)",
   "region": "North America",
   "about": "Real female speaker · American · 12.2s clip"
  },
  {
   "id": "ref:uk-southern",
   "name": "British (Southern England)",
   "region": "British Isles",
   "about": "Real male speaker · British · 12.8s clip"
  },
  {
   "id": "ref:irish",
   "name": "Irish",
   "region": "British Isles",
   "about": "Real female speaker · Irish · 12.5s clip"
  },
  {
   "id": "ref:scottish",
   "name": "Scottish",
   "region": "British Isles",
   "about": "Real male speaker · Scottish (Fife) · 13.6s clip"
  },
  {
   "id": "ref:ghanaian",
   "name": "Ghanaian",
   "region": "Africa",
   "about": "Real female speaker · Ghanaian · 14.8s clip"
  },
  {
   "id": "ref:kenyan",
   "name": "Kenyan",
   "region": "Africa",
   "about": "Real male speaker · Kenyan · 17.1s clip"
  },
  {
   "id": "ref:nigerian",
   "name": "Nigerian",
   "region": "Africa",
   "about": "Real female speaker · Afrian · 13.5s clip"
  },
  {
   "id": "ref:south-african",
   "name": "South African",
   "region": "Africa",
   "about": "Real male speaker · South African English · 12.7s clip"
  },
  {
   "id": "ref:jamaican",
   "name": "Jamaican",
   "region": "Caribbean",
   "about": "Real female speaker · Jamaican · 14.5s clip"
  },
  {
   "id": "ref:indian",
   "name": "Indian",
   "region": "South Asia",
   "about": "Real female speaker · Standard Indian English · 14.1s clip"
  },
  {
   "id": "ref:arabic-egypt",
   "name": "Arabic (Egypt)",
   "region": "Middle East",
   "about": "Real male speaker · Egyptian · 17.9s clip"
  },
  {
   "id": "ref:hebrew-israel",
   "name": "Hebrew (Israel)",
   "region": "Middle East",
   "about": "Real male speaker · Israeli · 15.7s clip"
  },
  {
   "id": "ref:bulgarian",
   "name": "Bulgarian",
   "region": "Europe",
   "about": "Real male speaker · Bulgarian · 16.9s clip"
  },
  {
   "id": "ref:catalan",
   "name": "Catalan",
   "region": "Europe",
   "about": "Real female speaker · Catalan · 13.0s clip"
  },
  {
   "id": "ref:dutch",
   "name": "Dutch",
   "region": "Europe",
   "about": "Real male speaker · Dutch · 12.8s clip"
  },
  {
   "id": "ref:french",
   "name": "French",
   "region": "Europe",
   "about": "Real female speaker · French · 18.0s clip"
  },
  {
   "id": "ref:german",
   "name": "German",
   "region": "Europe",
   "about": "Real female speaker · German · 16.9s clip"
  },
  {
   "id": "ref:italian",
   "name": "Italian",
   "region": "Europe",
   "about": "Real female speaker · italian · 12.5s clip"
  },
  {
   "id": "ref:lithuanian",
   "name": "Lithuanian",
   "region": "Europe",
   "about": "Real male speaker · Lithuanian (eastern European) · 16.0s clip"
  },
  {
   "id": "ref:romanian",
   "name": "Romanian",
   "region": "Europe",
   "about": "Real female speaker · Romanian · 16.5s clip"
  },
  {
   "id": "ref:spanish",
   "name": "Spanish (Spain)",
   "region": "Europe",
   "about": "Real male speaker · Spanish American · 12.0s clip"
  },
  {
   "id": "ref:brazilian",
   "name": "Brazilian Portuguese",
   "region": "Latin America",
   "about": "Real male speaker · Brazilian accent · 17.2s clip"
  },
  {
   "id": "ref:latin-american",
   "name": "Latin American Spanish",
   "region": "Latin America",
   "about": "Real female speaker · Latin · 12.4s clip"
  },
  {
   "id": "ref:chinese",
   "name": "Chinese (Mandarin)",
   "region": "East & Southeast Asia",
   "about": "Real male speaker · Chinese accent or mixed accent(US, UK, China..) perhaps · 14.8s clip"
  },
  {
   "id": "ref:indonesian",
   "name": "Indonesian",
   "region": "East & Southeast Asia",
   "about": "Real female speaker · Indonesian · 14.3s clip"
  },
  {
   "id": "ref:japanese",
   "name": "Japanese",
   "region": "East & Southeast Asia",
   "about": "Real female speaker · Japanese · 12.4s clip"
  },
  {
   "id": "ref:vietnamese",
   "name": "Vietnamese",
   "region": "East & Southeast Asia",
   "about": "Real female speaker · Vietnamese · 12.0s clip"
  }
 ],
 "default": [
  "uk",
  "us",
  "au"
 ]
};
