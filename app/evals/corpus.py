"""Offline corpus backing ``golden_set.json``: 18 labelled documents + distractors.

Distractors are deliberately close in topic (other cities, other planets, other
physical constants) so retrieval has to discriminate rather than pick the only
candidate. Without a corpus the retrieval metrics in ``retrieval.py`` were unit-tested
but never exercised end to end.
"""

CORPUS: dict[str, str] = {
    # --- labelled targets, referenced by golden_set.json ---
    "doc_eiffel": (
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars. "
        "It was designed by the engineer Gustave Eiffel and completed in 1889 for "
        "the World's Fair. Standing 330 metres tall, it remained the tallest "
        "man-made structure in the world for 41 years. It is located in the city "
        "of Paris, in the country of France, and is the most visited paid monument "
        "on Earth."
    ),
    "doc_paris": (
        "Paris is the capital and most populous city of France, situated on the "
        "river Seine in the north of the country. The city is organised into twenty "
        "arrondissements and is known for its museums, boulevards and landmarks. "
        "Major sites in Paris include the Louvre, Notre-Dame cathedral and the "
        "Eiffel Tower."
    ),
    "doc_water_phase": (
        "Water changes phase at well-known temperatures under standard atmospheric "
        "pressure. The boiling point of water at sea level is 100 degrees Celsius, "
        "the temperature at which liquid water becomes vapour. The freezing point "
        "of water is 0 degrees Celsius, where liquid water turns to ice. Both "
        "values shift with altitude and dissolved solutes."
    ),
    "doc_photosynthesis": (
        "Photosynthesis is the process by which green plants, algae and some "
        "bacteria convert sunlight into chemical energy. Chlorophyll in the "
        "chloroplasts absorbs light, and the plant combines carbon dioxide and "
        "water to produce glucose and release oxygen. This process underpins "
        "almost all food chains on the planet."
    ),
    "doc_solar_system": (
        "The Solar System consists of the Sun and the objects bound to it by "
        "gravity. There are 8 planets in the Solar System: Mercury, Venus, Earth, "
        "Mars, Jupiter, Saturn, Uranus and Neptune. Pluto was reclassified as a "
        "dwarf planet in 2006. The largest planet in the Solar System is the gas "
        "giant Jupiter."
    ),
    "doc_shakespeare": (
        "William Shakespeare was an English playwright and poet, widely regarded as "
        "the greatest writer in the English language. He wrote the play Romeo and "
        "Juliet, as well as Hamlet, Macbeth and King Lear. His works were first "
        "collected in the First Folio of 1623."
    ),
    "doc_physics_constants": (
        "Physical constants are fixed quantities used throughout physics. The speed "
        "of light in a vacuum is exactly 299792458 metres per second and is denoted "
        "by the letter c. The gravitational constant and the Planck constant are "
        "likewise fundamental to modern physics."
    ),
    "doc_carbon_cycle": (
        "The carbon cycle describes how carbon moves between the atmosphere, oceans "
        "and living organisms. Humans and animals exhale carbon dioxide as a waste "
        "product of respiration, and plants absorb that carbon dioxide during "
        "photosynthesis. Combustion of fossil fuels adds additional carbon dioxide "
        "to the atmosphere."
    ),
    "doc_periodic_table": (
        "The periodic table organises the chemical elements by atomic number. The "
        "chemical symbol for gold is Au, from the Latin aurum, and gold has atomic "
        "number 79. Silver carries the symbol Ag and iron the symbol Fe."
    ),
    "doc_wwii": (
        "The Second World War was a global conflict that began in 1939 and ended in "
        "1945. Fighting in Europe concluded in May 1945 with the surrender of "
        "Germany, and the war in the Pacific ended in September 1945. It remains the "
        "deadliest conflict in human history."
    ),
    "doc_jupiter": (
        "Jupiter is the fifth planet from the Sun and the largest in the Solar "
        "System, a gas giant with a mass more than twice that of all other planets "
        "combined. Its Great Red Spot is a storm that has raged for centuries, and "
        "it has dozens of known moons including Io, Europa and Ganymede."
    ),
    "doc_geography": (
        "Physical geography divides the land surface of Earth into large "
        "landmasses. There are 7 continents on Earth: Africa, Antarctica, Asia, "
        "Australia, Europe, North America and South America. Together they cover "
        "roughly 29 percent of the surface of the planet."
    ),
    "doc_japan": (
        "Japan is an island country in East Asia comprising four main islands. The "
        "capital city of Japan is the metropolis Tokyo, which is also its largest "
        "urban area. The Japanese language is written with kanji, hiragana and "
        "katakana."
    ),
    "doc_brazil": (
        "Brazil is the largest country in South America by area and population. The "
        "language primarily spoken in Brazil is Portuguese, a legacy of colonisation, "
        "which distinguishes it from its Spanish-speaking neighbours. Its capital is "
        "Brasilia and its largest city is Sao Paulo."
    ),
    "doc_relativity": (
        "The theory of general relativity describes gravity as the curvature of "
        "spacetime caused by mass and energy. It was published in 1915 and predicted "
        "the bending of light by gravity, later confirmed during a solar eclipse. It "
        "supersedes Newtonian gravitation at large scales."
    ),
    "doc_einstein": (
        "Albert Einstein was a theoretical physicist born in Germany in 1879. He "
        "developed the theory of general relativity and earlier the special theory "
        "of relativity, and received the Nobel Prize in Physics in 1921 for his work "
        "on the photoelectric effect."
    ),
    "doc_cell_biology": (
        "The cell is the basic structural unit of living organisms. The mitochondria "
        "is the organelle known as the powerhouse of the cell, generating adenosine "
        "triphosphate through respiration. The nucleus stores genetic material and "
        "ribosomes assemble proteins."
    ),
    "doc_geometry": (
        "Polygons are classified by their number of sides. A triangle has three "
        "sides, a quadrilateral four, a pentagon five, and a hexagon has 6 sides. "
        "The interior angles of a hexagon sum to 720 degrees."
    ),
    # --- distractors: topically adjacent, not relevant ---
    "doc_london": (
        "London is the capital city of the United Kingdom, situated on the river "
        "Thames. It is home to the Tower of London, Big Ben and the Palace of "
        "Westminster, and is one of the most visited cities in the world."
    ),
    "doc_rome": (
        "Rome is the capital city of Italy and was the centre of the Roman Empire. "
        "The Colosseum and the Pantheon remain among the most visited monuments in "
        "Europe, and Vatican City lies within its boundaries."
    ),
    "doc_statue_liberty": (
        "The Statue of Liberty is a colossal neoclassical sculpture on Liberty "
        "Island in New York Harbor. It was a gift from the people of France and was "
        "dedicated in 1886, designed with an iron framework by Gustave Eiffel."
    ),
    "doc_mars": (
        "Mars is the fourth planet from the Sun, a terrestrial world with a thin "
        "carbon dioxide atmosphere. It has two small moons, Phobos and Deimos, and "
        "hosts Olympus Mons, the tallest volcano in the Solar System."
    ),
    "doc_saturn": (
        "Saturn is the sixth planet from the Sun and the second largest in the Solar "
        "System, a gas giant famous for its extensive ring system composed of ice "
        "and rock particles."
    ),
    "doc_ethanol_phase": (
        "Ethanol boils at 78 degrees Celsius and freezes at minus 114 degrees "
        "Celsius under standard pressure. These values make it a common solvent and "
        "antifreeze component in laboratory and industrial settings."
    ),
    "doc_thermodynamics": (
        "Thermodynamics studies heat, work and temperature. Absolute zero is defined "
        "as minus 273.15 degrees Celsius, the point at which particle motion is at "
        "its minimum. The laws of thermodynamics govern energy conservation and "
        "entropy."
    ),
    "doc_respiration": (
        "Cellular respiration is the process by which cells break down glucose to "
        "release energy, consuming oxygen and producing carbon dioxide and water. It "
        "is in effect the reverse of photosynthesis."
    ),
    "doc_marlowe": (
        "Christopher Marlowe was an English playwright and contemporary of "
        "Shakespeare, author of Doctor Faustus and Tamburlaine. He died in 1593 at "
        "the age of twenty-nine."
    ),
    "doc_dickens": (
        "Charles Dickens was an English novelist of the Victorian era who wrote "
        "Oliver Twist, Great Expectations and A Tale of Two Cities. His works were "
        "originally published in serial form."
    ),
    "doc_wwi": (
        "The First World War began in 1914 and ended in 1918 with the armistice of "
        "11 November. It reshaped the political map of Europe and led to the "
        "dissolution of several empires."
    ),
    "doc_cold_war": (
        "The Cold War was a period of geopolitical tension between the United States "
        "and the Soviet Union lasting from 1947 until 1991. It was characterised by "
        "proxy conflicts and a nuclear arms race rather than direct fighting."
    ),
    "doc_china": (
        "China is a country in East Asia and the most populous nation in the world. "
        "Its capital city is Beijing, and Mandarin Chinese is the official spoken "
        "language."
    ),
    "doc_argentina": (
        "Argentina is a country in South America whose capital is Buenos Aires. The "
        "language primarily spoken in Argentina is Spanish, and its territory "
        "stretches from the Andes to the Atlantic."
    ),
    "doc_newton": (
        "Isaac Newton was an English mathematician and physicist who formulated the "
        "laws of motion and universal gravitation, published in the Principia in "
        "1687. He also developed calculus independently of Leibniz."
    ),
    "doc_quantum": (
        "Quantum mechanics describes physical phenomena at atomic scales. The Planck "
        "constant relates a photon's energy to its frequency, and the uncertainty "
        "principle limits simultaneous knowledge of position and momentum."
    ),
    "doc_plant_anatomy": (
        "Plant anatomy studies the internal structure of plants. Roots absorb water "
        "and minerals, the stem transports them through xylem and phloem, and leaves "
        "host the chloroplasts where light is captured."
    ),
    "doc_trigonometry": (
        "Trigonometry relates the angles and side lengths of triangles. The sine, "
        "cosine and tangent functions underpin the field, and the interior angles of "
        "any triangle sum to 180 degrees."
    ),
}
