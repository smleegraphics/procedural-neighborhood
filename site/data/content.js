// Site content as data: edit here (or regenerate with scripts/site/build_site_data.py), not in index.html.
window.SITE = {
  // The HDA chain, one entry per NBHD HDA (`title` is its name on the site). `stages` name entries of neighborhood.plan.STAGES (data/schema.js gives
  // their modules and the settings each reads); key parameters are derived from them.
  // Picture: `plot` = plan layers (plan.js) drawn from data/map.js, `view` = [x, y, w, h] world
  // meters; or `shot` = an id in site/shots.json (`credit` labels it); or `tree` = the USD file
  // tree. A stage with none of these shows no picture.
  pipeline: [
    { title: "Streets", stages: ["net", "edges"], plot: ["roads"],
      decides: "An arterial and the collector roads split the map into superblocks, and each block gets one street pattern: cul-de-sac, loop, crescent, grid, estate or green. Every bend is a circular curve no tighter than its road class allows, and side streets snap onto their parent road. Then each street gets its sidewalk, curb and stone wall." },
    { title: "Lots", stages: ["lots"], plot: ["roads", "lotlines"],
      decides: "Lots are cut along each street at lot widths, with pie-shaped lots around the cul-de-sac bulbs and flag lots deep inside the blocks, reached by long private drives. Every lot remembers how it gets to the street." },
    { title: "House Placement", stages: ["placements"], plot: ["roads", "lotlines", "placement"], view: [-140, -85, 120, 75],
      decides: "Before any house is built, this picks its style, its setback (shared along each side of a street, like the township's rule), the space it has to fit in, what kind of garage it has and on which side, and where the driveway runs." },
    { title: "Houses", stages: ["houses"], plot: ["roads", "lotlines", "houses"], view: [-140, -85, 120, 75],
      decides: "A house is a few boxes, each with its own gable or hip roof. Style rules split the walls into floors, bays, windows and doors, and a shared kit of instanced pieces dresses them. There are 4 Bryn Mawr styles so far." },
    { title: "Yard Layout", stages: ["yards", "ground"], plot: ["ground", "zones", "roads", "houses"], view: [-140, -85, 120, 75],
      decides: "The yard is laid out around the actual house: a front walk from the real front door, a patio off the back door, and sometimes a pool. Whatever's left of the lot becomes lawns, beds and side yards, with walls, hedges or fences to suit the yard, a mailbox, and ground under every square meter." },
    { title: "Trees", stages: ["trees"], plot: ["ground", "zones", "roads", "houses", "trees"], view: [-140, -85, 120, 75],
      decides: "Trees are placed by zone: street trees down each grass strip, a feature tree or two on each lawn, woods behind the deep lots and parkland on open land. Trunks stay off the paving and crowns stay clear of the houses." },
    { title: "Cars & People", stages: ["mobility", "traffic"], plot: ["ground", "zones", "roads", "houses", "agents"], view: [-140, -85, 120, 75],
      decides: "The plan gives a lane graph, parking spots and a walking graph, and every car and person belongs to a household. Cars drive closed routes that loop every 120 seconds without a visible seam, slowing for curves and stop signs, and walkers stay out of anything standing." },
    { title: "Cameras", stages: ["cameras"], plot: ["ground", "zones", "roads", "houses", "cameras"], view: [-140, -85, 120, 75],
      decides: "Every home gets 3 cameras, at the front door, the drive and the back, each aimed at what it guards and mounted 2.1–3 m up with a real sensor and lens preset. Every export checks that their view is clear and that they cover what they should." },
    { title: "Environment", stages: ["environment", "streetlights", "house_lights"], shot: "clip_dusk",
      decides: "The sun comes from the date and time at Bryn Mawr, with a physical sky image, cloud cover and exposure, and light in real units (lux and nits). At night the porch lights, streetlights and windows come on." },
    { title: "Surroundings", stages: ["surroundings"], shot: "isaac_aerial",
      decides: "The surroundings are there so you usually can't see where the map ends. Roads run on past the edge, the houses and trees around it thicken into a tree line, and low hills go out to 5 km with haze baked into their colors. A check makes sure no camera ray below the horizon reaches empty space." },
    { title: "USD Export", stages: [], tree: true,
      decides: "This writes scene.usda (Z-up, meters, 60 fps, /World) with one layer per concern and a manifest.json, then checks the result. The Houdini button and the headless command write identical files." }
  ],
  // Assets: one card per category, picture img/assets/<id>.jpg (a placeholder until it exists; optional
  // cards are left out instead). Counts from assets/*/library.json and the code; sources and the
  // CC BY credits from ASSETS.md. `wide` spans the full row (for a long lineup).
  ccby: "https://creativecommons.org/licenses/by/4.0/",
  assets: [
    {
      "id": "houses",
      "title": "Houses",
      "p": "4 styles: stone colonial, Tudor revival, clapboard colonial and stone ranch. Each house is built from a kit of windows, shutters, doors, dormers, porches and garages.",
      "alt": "The four house styles, labeled: a stone colonial with a dormer, shutters and a garage, a Tudor revival with a garage, a clapboard colonial with a porch and garage, and a stone ranch with a garage.",
      "source": "Built procedurally in Houdini, including the window, door and shutter kit. Wall, roof and siding textures: Poly Haven and ambientCG (CC0)."
    },
    {
      "id": "trees",
      "title": "Trees",
      "p": "3 species (oak, spruce and azalea) in 12 variants.",
      "alt": "All 12 tree models, labeled: Azalea 1 to 3, Oak 1 to 6 and Spruce 1 to 3.",
      "source": "Grown in Houdini with the SideFX Labs tree tools. Leaf, needle and bark maps: Poly Haven (CC0)."
    },
    {
      "id": "plants",
      "title": "Plants",
      "p": "28 variants of 15 kinds (one of each kind shown) for the beds, back corners and window boxes: shrubs, perennials, flowers, lilacs and ferns.",
      "alt": "One of each of the 15 garden plant kinds: shrubs, perennials, flowers, lilacs and ferns.",
      "source": "8 from Sketchfab (CC BY 4.0) and 7 from Poly Haven (CC0), cut down and color-matched for the scene.",
      "credits": [
        {
          "text": "Rose bush by RosticOstafi",
          "url": "https://sketchfab.com/3d-models/rose-bush-3f97dc47b0fd4b1382f169d2f1d3b309"
        },
        {
          "text": "Hydrangea by hui.an.michelle.li",
          "url": "https://sketchfab.com/3d-models/hydrangea-d2213888b4974bd8a58a8c82e70a79db"
        },
        {
          "text": "Stachys monieri 'Hummelo'_A by Livin Vision",
          "url": "https://sketchfab.com/3d-models/stachys-monieri-hummelo-a-0c1f1e1bc488444c8c5931d8c51ffedc"
        },
        {
          "text": "Realistic HD Large-leaved lupine (5/18) by PlantCatalog",
          "url": "https://sketchfab.com/3d-models/realistic-hd-large-leaved-lupine-518-787816e2961c45849c2d6a4fe13e212a"
        },
        {
          "text": "Japanese Spindle Tree - Japanese Euonymus by ezda.zvezda",
          "url": "https://sketchfab.com/3d-models/japanese-spindle-tree-japanese-euonymus-d51fd5892b304fd19acac6b080525923"
        },
        {
          "text": "Lilac bush pack (12 vars, LODs, game ready) by LOLIPOP",
          "url": "https://sketchfab.com/3d-models/lilac-bush-pack-12-vars-lods-game-ready-10312697ec994fc99355cb94f1963a2e"
        },
        {
          "text": "Orange flowers - calendula by Maf'j Alvarez",
          "url": "https://sketchfab.com/3d-models/orange-flowers-calendula-59a9c7226ded4090809783702d5da478"
        },
        {
          "text": "Margarita flower bush by Maf'j Alvarez",
          "url": "https://sketchfab.com/3d-models/margarita-flower-bush-c88faac7729b49e688dbc4d95f182168"
        }
      ]
    },
    {
      "id": "props",
      "title": "Props",
      "p": "20 prop models (each umbrella's canopy and pole shown together): sheds, play sets, grills, loungers, patio umbrellas, tables, chairs and mailboxes, plus a lamp post, a basketball hoop and a pool gate.",
      "alt": "The prop models, labeled: a basketball hoop, lamp post, pool gate, tables, chairs, a garden shed, grills, two patio umbrellas, a play set, loungers and mailboxes.",
      "source": "Sketchfab (CC BY 4.0) and Poly Haven (CC0: the chairs and tables). The lamp post, basketball hoop, long dining table and pool gate are built procedurally.",
      "credits": [
        {
          "text": "Gas Grill by wendyanna",
          "url": "https://sketchfab.com/3d-models/gas-grill-bf4c7bcb6d184667822986614a7c5e97"
        },
        {
          "text": "Propane Grill by ghostbusterjeffrey",
          "url": "https://sketchfab.com/3d-models/propane-grill-cef10222f7fa40e183d0ee8e35652ed5"
        },
        {
          "text": "Sun lounger 3D by rodestrela",
          "url": "https://sketchfab.com/3d-models/sun-lounger-3d-974e74f55bbd4dc9a85c4a48fc987a18"
        },
        {
          "text": "teak sun lounger by nonsenseblve",
          "url": "https://sketchfab.com/3d-models/teak-sun-lounger-a150189e9a92485897ed2dcfc1856c17"
        },
        {
          "text": "Home US Mailbox by Glowbox 3D",
          "url": "https://sketchfab.com/3d-models/home-us-mailbox-132c790ac74c42a0bb1a5fc7e3d43d7e"
        },
        {
          "text": "Mailbox LP by yevheniia",
          "url": "https://sketchfab.com/3d-models/mailbox-lp-52cd14f6b8f54bb6bb26d728c02fd9e2"
        },
        {
          "text": "White outdoor Umbrella by Ngo.Phuoc.Truong",
          "url": "https://sketchfab.com/3d-models/white-outdoor-umbrella-d6c9705a4f8e421ea473196ab9910088"
        },
        {
          "text": "Outdoor umbrella by Khoa Nguyen",
          "url": "https://sketchfab.com/3d-models/outdoor-umbrella-258d0f6f96274a06b806e6f0ca399a8c"
        },
        {
          "text": "Wooden Garden Shed by Poligonik",
          "url": "https://sketchfab.com/3d-models/wooden-garden-shed-9211065317ae4705b4b42bcb336585a4"
        },
        {
          "text": "Backyard playset (scanned with Dot3D + Claude) by DotProduct",
          "url": "https://sketchfab.com/3d-models/backyard-playset-scanned-with-dot3d-claude-d53382042f2f424e83f5e4368866fb96"
        }
      ]
    },
    {
      "id": "cars",
      "title": "Cars",
      "p": "10 car models in 6 classes, each class sized from a real car's spec sheet, from a compact hatchback to a full-size crew-cab pickup.",
      "alt": "Six car models in a row on gray ground: red sedan, blue hatchback, white SUV, gray large SUV, silver minivan and yellow pickup.",
      "source": "Sketchfab (CC BY 4.0), converted to USD and scaled to each class.",
      "credits": [
        {
          "text": "Generic passenger car pack by comrade1280",
          "url": "https://sketchfab.com/3d-models/generic-passenger-car-pack-20f9af9b8a404d5cb022ac6fe87f21f5"
        },
        {
          "text": "Kiri '10 - Low poly model by DanielZhabotinsky",
          "url": "https://sketchfab.com/3d-models/kiri-10-low-poly-model-7fd6e15785fa4aa9bfd6e31eb7c97ba6"
        },
        {
          "text": "Ace '11 - Low Poly model by DanielZhabotinsky",
          "url": "https://sketchfab.com/3d-models/ace-11-low-poly-model-055ff8a21b8d4d279debca089e2fafcd"
        },
        {
          "text": "Urban '10 - Low poly model by DanielZhabotinsky",
          "url": "https://sketchfab.com/3d-models/urban-10-low-poly-model-2866efdfa943484391ef8313768e074d"
        },
        {
          "text": "2015 Hyundai Tucson by razor24",
          "url": "https://sketchfab.com/3d-models/2015-hyundai-tucson-7674a3bd168a451daf73fc0a33d39589"
        }
      ]
    },
    {
      "id": "people",
      "title": "People",
      "optional": true,
      "p": "14 people (6 women, 6 men and 2 children), each with a walk and an idle animation.",
      "alt": "The 14 people models walking in a row: women and men in everyday and work clothes, and two children.",
    "wide": true,
      "source": "Microsoft Rocketbox (MIT license), posed and retargeted for the scene.",
      "credits": [
        {
          "text": "Microsoft Rocketbox",
          "url": "https://github.com/microsoft/Microsoft-Rocketbox"
        }
      ]
    }
  ],
  // What's next, grouped: [group, [[title, one line], ...]].
  next: [
    [
      "Sensors",
      [
        [
          "IR night mode",
          "Most real security cameras switch to infrared after dark; an IR light per camera and a near-infrared reflectance per material would make foliage come out bright and asphalt dark."
        ],
        [
          "LiDAR and other sensors",
          "LiDAR, radar and thermal properties on the kit pieces, so a brick wall and a hedge read differently to a LiDAR, plus a dataset export that uses the labels the scene already has."
        ]
      ]
    ],
    [
      "Look",
      [
        [
          "Translucent leaves",
          "The leaves don't let light through yet, so a camera under a tree sees the canopy lit only by the sky through the gaps; a thin, translucent leaf material would probably fix that."
        ],
        [
          "Car and people colors that share geometry",
          "Snap each car's and person's color to a few shared looks per model, as the trees do, so Isaac can share their geometry (per-tree tints once took the scene to 20 GB)."
        ],
        [
          "More variety",
          "More house styles (Dutch colonials, foursquares, twins etc.), fall color and bare winter trees, and wet roads and fog."
        ]
      ]
    ],
    [
      "Scale",
      [
        [
          "Blocks past the map edge",
          "Low-detail blocks from the same generator (streets and box houses), where today there are only roads with simple houses and then forest."
        ],
        [
          "Real places",
          "Bryn Mawr's actual streets from OpenStreetMap and real elevation from USGS through the same steps, so a generated Bryn Mawr can sit next to the real one."
        ],
        [
          "Scaling out",
          "Thousands of seeds in batch with PDG or a cloud queue, and scenes assembled from pre-built assets in plain Python for teams without a Houdini license."
        ],
        [
          "One vegetation-density knob",
          "One knob that thins or thickens trees, shrubs and beds together, instead of today's 2 tree settings, so \"a leafier street\" is a single change."
        ]
      ]
    ]
  ]
};
