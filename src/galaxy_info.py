"""Short reference notes about the ten Galaxy10 classes.

FACTS are given to the language model as the only material it may rely on,
so that it does not invent details. FALLBACK_DESCRIPTIONS are shown when the
language model is not available (no API key, no network, rate limit).
Both were checked against the Galaxy Zoo DECaLS paper, NASA and ESA/Hubble
pages and the other references listed in SOURCES.
"""

from src.config import CLASS_NAMES

COMMON_FACTS = (
    "The images are 256x256 pixel colour cut-outs from the DECaLS survey (DECam Legacy Survey, "
    "part of the DESI Legacy Imaging Surveys), with the g, r and z bands shown as blue, green and "
    "red and the galaxy in the centre. In these colours, blue light comes mostly from young, hot "
    "stars in star-forming regions, and yellow-red light mostly from older stars; dust can also "
    "make light look redder. The class labels come from votes of Galaxy Zoo volunteers "
    "(Galaxy Zoo DECaLS)."
)

FACTS = {
    "Disturbed Galaxies": (
        "A galaxy whose shape is distorted or lopsided, but with no clearly separate second "
        "galaxy colliding with it. It may still show traces of arms or a smooth body. Such "
        "distortions are usually left by gravitational (tidal) interactions: either a recent "
        "merger that is now over, or a close encounter with a neighbour. "
        "Look for: lopsided or warped discs, asymmetric light, faint tails or plumes. "
        "Example: Messier 82, whose disc was disturbed by a close encounter with Messier 81 and "
        "which now forms stars very quickly (a starburst galaxy)."
    ),
    "Merging Galaxies": (
        "Two or more galaxies that appear to be colliding and are likely to become one galaxy "
        "(some pairs only overlap by chance along our line of sight). Gravity pulls stars and "
        "gas out into long tidal tails and bridges, and the collision often triggers bursts of "
        "star formation. Stars themselves almost never collide, because the distances between "
        "them are huge. Look for: two bright cores close together, tails, shells or overlapping "
        "discs. Examples: the Antennae Galaxies (NGC 4038/4039) and the Mice Galaxies (NGC 4676), "
        "both named after their long tidal tails (like insect antennae and mouse tails)."
    ),
    "Round Smooth Galaxies": (
        "A smooth, nearly circular galaxy with no spiral arms or disc features, the shape of "
        "an elliptical galaxy seen almost round. Such galaxies are mostly made of old stars, "
        "contain little cold gas and form few new stars, so they usually look yellow-red. "
        "Look for: light that fades smoothly and evenly from a bright centre in all directions. "
        "Example: Messier 87, a giant elliptical galaxy in the Virgo Cluster whose central "
        "black hole was imaged by the Event Horizon Telescope in 2019."
    ),
    "In-between Round Smooth Galaxies": (
        "A smooth galaxy without arms that is somewhat elongated: between round and "
        "cigar-shaped. These are mostly elliptical or lenticular (S0) galaxies, with old stars "
        "and little star formation. Look for: smooth light, an oval outline, no arms, bar or "
        "clumps. Example: Messier 59, an elongated (E5) elliptical galaxy in the Virgo Cluster."
    ),
    "Cigar Shaped Smooth Galaxies": (
        "A smooth galaxy that is strongly elongated, like a cigar or a spindle. Many are "
        "lenticular (S0) galaxies seen nearly edge-on, whose smooth disc shows no arms or dust "
        "lane, so volunteers judged them smooth; some are very elongated elliptical galaxies. "
        "Look for: a long, narrow, smooth shape that is brightest in the middle. Example: the "
        "Spindle Galaxy NGC 3115, a lenticular galaxy seen almost edge-on. Note that Messier 82, "
        "nicknamed the Cigar Galaxy, is not smooth: it is a dusty starburst galaxy disturbed by "
        "its neighbour Messier 81."
    ),
    "Barred Spiral Galaxies": (
        "A spiral galaxy with a straight bar of stars crossing its centre; the spiral arms "
        "usually start at the ends of the bar. Bars move gas towards the centre of the galaxy. "
        "About two thirds of nearby spiral galaxies have a bar if weak bars are included; "
        "strong, obvious bars are seen in roughly a third. The Milky Way is a barred spiral too. "
        "Look for: an elongated bright bar through the nucleus with arms attached to its ends. "
        "Examples: NGC 1300 and NGC 1365."
    ),
    "Unbarred Tight Spiral Galaxies": (
        "A spiral galaxy without a bar whose arms are tightly wound around the centre. In the "
        "classic Hubble scheme, tightly wound arms go with a large central bulge (types Sa-Sb), "
        "although in real galaxies this link is only weak. Look for: smooth arms that wrap "
        "closely around a prominent centre, no bar. Example: Messier 81 (Bode's Galaxy)."
    ),
    "Unbarred Loose Spiral Galaxies": (
        "A spiral galaxy without a bar whose arms are loosely wound and open, often with a "
        "small central bulge (types Sc-Sd in the Hubble classification). The arms are rich in "
        "gas and contain many young blue stars and star-forming regions. Look for: open, "
        "sometimes clumpy arms spreading far from a small centre, no bar. Example: Messier 74 "
        "(the Phantom Galaxy)."
    ),
    "Edge-on Galaxies without Bulge": (
        "A disc galaxy seen (almost) exactly from the side, so it looks like a thin line or "
        "needle, with no visible bulge in the middle. Very thin examples are called superthin "
        "galaxies; they are usually faint, gas-rich discs. Look for: a thin straight streak of "
        "light of nearly the same thickness along its length. Example: the superthin galaxy UGC 7321."
    ),
    "Edge-on Galaxies with Bulge": (
        "A disc galaxy seen from the side with a clear rounded bulge of stars sticking out of "
        "the disc in the middle. A dark dust lane often runs along the disc. Look for: a thin "
        "disc with a bright central bump above and below it. Examples: the Sombrero Galaxy "
        "(Messier 104, seen nearly edge-on) and the Needle Galaxy (NGC 4565)."
    ),
}

FALLBACK_DESCRIPTIONS = {
    "Disturbed Galaxies": (
        "This galaxy looks disturbed: its shape is distorted or lopsided, but no separate second "
        "galaxy is clearly colliding with it. Such distortions are usually left by gravity: "
        "either a recent merger that is now over, or a close encounter with a neighbouring "
        "galaxy that pulled on its stars and gas.\n\n"
        "A well-known example is Messier 82. A past encounter with its neighbour Messier 81 "
        "disturbed its disc and set off a burst of star formation.\n\n"
        "In the image, look for a lopsided or warped shape, light that is brighter on one side, "
        "and faint tails or plumes around the galaxy."
    ),
    "Merging Galaxies": (
        "This image seems to show galaxies in the middle of a collision. Over hundreds of "
        "millions to about a billion years they are likely to combine into a single galaxy "
        "(sometimes two galaxies only overlap by chance along our line of sight). Gravity pulls "
        "stars and gas out into long tails and bridges, and the compressed gas often forms many "
        "new stars. Individual stars almost never hit each other, because the space between "
        "them is enormous.\n\n"
        "Famous examples are the Antennae Galaxies (NGC 4038/4039) and the Mice Galaxies (NGC 4676), "
        "both named after their long tidal tails.\n\n"
        "In the image, look for two bright cores close together, curved tails or shells of light, "
        "and discs that overlap."
    ),
    "Round Smooth Galaxies": (
        "This looks like a smooth, round galaxy: an elliptical galaxy seen almost circular. It has "
        "no spiral arms. It consists mostly of old stars and contains little cold gas, so few new "
        "stars form, which gives it a yellow-red colour.\n\n"
        "A famous example is Messier 87 in the Virgo Cluster, a giant elliptical galaxy whose "
        "central black hole was photographed by the Event Horizon Telescope in 2019.\n\n"
        "In the image, look for light that fades smoothly and evenly from a bright centre in all "
        "directions, without arms, bars or clumps."
    ),
    "In-between Round Smooth Galaxies": (
        "This looks like a smooth galaxy that is somewhat elongated, between round and "
        "cigar-shaped. Galaxies like this are usually elliptical or lenticular galaxies made of "
        "old stars, with little gas and little star formation.\n\n"
        "An example is Messier 59, an elongated elliptical galaxy in the Virgo Cluster.\n\n"
        "In the image, look for a smooth oval outline, light that fades gradually from the centre, "
        "and the absence of arms, bars or clumps."
    ),
    "Cigar Shaped Smooth Galaxies": (
        "This looks like a smooth galaxy that is strongly elongated, like a cigar or a spindle. "
        "Many such galaxies are lenticular galaxies seen almost edge-on whose smooth disc shows "
        "no arms or dust lane; some are very elongated elliptical galaxies.\n\n"
        "An example is the Spindle Galaxy, NGC 3115. Despite its nickname, the Cigar Galaxy "
        "Messier 82 is not of this type: it is a dusty starburst galaxy disturbed by its "
        "neighbour Messier 81.\n\n"
        "In the image, look for a long, narrow, smooth shape that is brightest in the middle."
    ),
    "Barred Spiral Galaxies": (
        "This looks like a barred spiral galaxy: a straight bar of stars runs through its centre, "
        "and the spiral arms begin at the ends of the bar. Bars funnel gas towards the centre of "
        "the galaxy. About two thirds of nearby spiral galaxies have a bar if weak bars are "
        "counted (strong bars appear in roughly a third), and our own Milky Way is one of them.\n\n"
        "Classic examples are NGC 1300 and NGC 1365.\n\n"
        "In the image, look for an elongated bright bar across the nucleus with arms attached to its ends."
    ),
    "Unbarred Tight Spiral Galaxies": (
        "This looks like a spiral galaxy without a bar whose arms are tightly wound around the "
        "centre. Many of them also have a large, bright central bulge of older stars.\n\n"
        "A well-known example is Messier 81, also called Bode's Galaxy.\n\n"
        "In the image, look for smooth arms that wrap closely around a bright centre, and check "
        "that no straight bar crosses the middle."
    ),
    "Unbarred Loose Spiral Galaxies": (
        "This looks like a spiral galaxy without a bar whose arms are loosely wound and open. "
        "Such galaxies usually have a small central bulge, and their arms are rich in gas, with "
        "many young blue stars and star-forming regions.\n\n"
        "A well-known example is Messier 74, the Phantom Galaxy.\n\n"
        "In the image, look for open, sometimes clumpy arms spreading far from a small centre, "
        "and no bar across the middle."
    ),
    "Edge-on Galaxies without Bulge": (
        "This looks like a disc galaxy seen (almost) exactly from the side, so it appears as a "
        "thin line, with no visible bulge in the middle. The thinnest ones are called superthin "
        "galaxies; they are usually faint, gas-rich discs.\n\n"
        "An example is the superthin galaxy UGC 7321.\n\n"
        "In the image, look for a thin straight streak of light that has nearly the same thickness "
        "along its whole length."
    ),
    "Edge-on Galaxies with Bulge": (
        "This looks like a disc galaxy seen from the side with a rounded bulge of stars in the "
        "middle. A dark lane of dust often runs along the disc.\n\n"
        "Famous examples are the Sombrero Galaxy (Messier 104, seen nearly edge-on) and the "
        "Needle Galaxy (NGC 4565).\n\n"
        "In the image, look for a thin disc with a bright bump in the centre that rises above and "
        "below the disc."
    ),
}

SOURCES = [
    "Walmsley et al. (2022), Galaxy Zoo DECaLS, MNRAS 509, 3966: https://arxiv.org/abs/2102.08414",
    "Galaxy10 DECaLS classes: https://astronn.readthedocs.io/en/latest/galaxy10.html",
    "NASA Science, galaxy types: https://science.nasa.gov/universe/galaxies/types/",
    "NASA Hubble Messier catalog (M59, M74, M81, M82, M87, M104): "
    "https://science.nasa.gov/mission/hubble/science/explore-the-night-sky/hubble-messier-catalog/",
    "NASA, NGC 1300 and the share of barred spirals: https://science.nasa.gov/asset/hubble/spiral-galaxy-ngc-1300",
    "ESA/Hubble, the Mice Galaxies: https://esahubble.org/images/heic0206b/",
    "Masters et al. (2019), bulge size and arm winding, MNRAS 487, 1808: "
    "https://ui.adsabs.harvard.edu/abs/2019MNRAS.487.1808M/abstract",
    "ESO, Event Horizon Telescope image of M87: https://www.eso.org/public/images/eso1907a/",
]

assert set(FACTS) == set(FALLBACK_DESCRIPTIONS) == set(CLASS_NAMES)
