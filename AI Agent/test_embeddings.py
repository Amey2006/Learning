from sentence_transformers import SentenceTransformer
import torch
device="cuda" if torch.cuda.is_available() else "cpu"
embedding_model=SentenceTransformer("multi-qa-mpnet-base-cos-v1",device=device)

text="""
The lion (Panthera leo) is a large cat of the genus Panthera, currently ranging only in Sub-Saharan Africa and India. It has a muscular, broad-chested body; a short, rounded head; round ears; and a dark, hairy tuft at the tip of its tail. It is sexually dimorphic; adult male lions are larger than females and have a prominent mane that extends from the head to the shoulders and chest.

The lion inhabits grasslands, savannahs, and shrublands. It is an apex and keystone predator, preying mostly on medium-sized and large hooved mammals. It is usually more diurnal than other wild cats, but when persecuted, it adapts to being active at night and at twilight. It is a social species, forming groups called prides. A lion pride consists of related females and cubs, and a few or one adult male who is unrelated to the females. Groups of female lions usually hunt together. Adult males often compete to keep or gain their membership in the pride.

During the Neolithic period, the lion ranged throughout Africa and Eurasia, from Southeast Europe to India. Still, it has been reduced to fragmented populations in sub-Saharan Africa and one population in western India. It has been listed as Vulnerable on the IUCN Red List since 1996 because populations in African countries have declined by about 43 since the early 1990s. Lion populations are untenable outside designated protected areas. Although the cause of the decline is not fully understood, habitat loss and conflicts with humans are the greatest causes for concern.

The lion has been extensively depicted in sculptures and paintings, on national flags, and in literature and films. It is one of the most widely recognised animal symbols in human culture. Lions have been kept in menageries since the time of the Roman Empire and have been a key species sought for exhibition in zoological gardens across the world since the late 18th century. Cultural depictions of lions have occurred worldwide, particularly as a symbol of power and royalty. They figure prominently as symbols and deities in ancient religions.

Etymology
The generic name Panthera is traceable to the classical Latin word 'panthēra' and the ancient Greek word πάνθηρ 'panther'.[4] The English word lion is derived via Anglo-Norman liun from Latin leōnem (nominative: leō), which in turn was a borrowing from ancient Greek λέων léōn. The Hebrew word לָבִיא lavi may also be related.[5]

Taxonomy
Panthera	
Snow leopard 

Tiger 

Jaguar 

Leopard 

Lion 

Phylogeny of the genus Panthera based on a 2016 nuclear DNA study[6]
Felis leo was the scientific name used by Carl Linnaeus in 1758, who described the lion in his work Systema Naturae.[3] The genus name Panthera was coined by Lorenz Oken in 1816.[7] Between the mid-18th and mid-20th centuries, 26 lion specimens were described and proposed as subspecies, of which 11 were recognised as valid in 2005.[2] They were distinguished mostly by the size and colour of their manes and skins.[8]

Subspecies
In the 19th and 20th centuries, several lion type specimens were described and proposed as subspecies, with about a dozen recognised as valid taxa until 2017.[2] Between 2008 and 2016, IUCN Red List assessors used only two subspecific names: P. l. leo for African lion populations, and P. l. persica for the Asiatic lion population.[1][9][10] In 2017, the Cat Classification Task Force of the Cat Specialist Group revised lion taxonomy, and recognises two subspecies based on results of several phylogeographic studies on lion evolution, namely:[11]

P. l. leo (Linnaeus, 1758)  the nominate lion subspecies includes the Asiatic lion, the regionally extinct Barbary lion, and lion populations in West and northern parts of Central Africa.[11] Synonyms include P. l. persica (Meyer, 1826), P. l. senegalensis (Meyer, 1826), P. l. kamptzi (Matschie, 1900), and P. l. azandica (Allen, 1924).[2] It has been called 'northern lion' and 'northern subspecies'.[12][13]
P. l. melanochaita (Smith, 1842)  includes the extinct Cape lion and lion populations in East and Southern African regions.[11] Synonyms include P. l. somaliensis (Noack 1891), P. l. massaica (Neumann, 1900), P. l. sabakiensis (Lönnberg, 1910), P. l. bleyenberghi (Lönnberg, 1914), P. l. roosevelti (Heller, 1914), P. l. nyanzae (Heller, 1914), P. l. hollisteri (Allen, 1924), P. l. krugeri (Roberts, 1929), P. l. vernayi (Roberts, 1948), and P. l. webbiensis (Zukowsky, 1964).[2][8] It has been referred to as 'southern subspecies' and 'southern lion'.[13]
Based on nuclear and mitochondrial DNA, the two subspecies can be further divided into seven clades. Scientists have recommended these clades as basal units for possible translocations of lions between different areas of occurrence.[14]

There is, however, some degree of overlap between the two groups in northern Central Africa. DNA analysis from a more recent study indicates that Central African lions are derived from both northern and southern lions, as they cluster with P. leo leo in mtDNA-based phylogenies. In contrast, their genomic DNA indicates a closer relationship with P. leo melanochaita.[15]

Lion samples from some parts of the Ethiopian Highlands cluster genetically with those from Cameroon and Chad, while lions from other areas of Ethiopia cluster with samples from East Africa. Researchers, therefore, assume Ethiopia is a contact zone between the two subspecies.[16] Genome-wide data of a wild-born historical lion sample from Sudan showed that it clustered with P. l. leo in mtDNA-based phylogenies, but with a high affinity to P. l. melanochaita; this suggested that the taxonomic position of lions in Central Africa may require revision.[17]

Fossil records
Other lion subspecies or sister species to the modern lion existed in prehistoric times:[18]

P. fossilis was larger than the modern lion and lived in the Middle Pleistocene in Eurasia.[19][20] Thought to be the ancestor of P. spelaea.[21]
P. spelaea, or the cave lion, lived in Eurasia and Beringia during the Late Pleistocene. It became extinct due to climate warming or human expansion, latest by 11,900 years ago.[22] Bone fragments excavated in European, North Asian, Canadian, and Alaskan caves indicate that it ranged from Europe across Siberia into western Alaska.[23] It likely derived from P. fossilis,[21] and was genetically isolated and highly distinct from the modern lion in Africa and Eurasia.[24][21] It is depicted in Paleolithic cave paintings, ivory carvings, and clay busts.[25]
P. atrox, or the American lion, ranged in the Americas from Canada to possibly Patagonia during the Late Pleistocene.[26] It diverged from the cave lion around 165,000 years ago.[27]
Additionally, in 1938, paleontologist Paulus Deraniyagala named a subspecies P. l. sinhaleyus based on two fossils, a lower left carnassial and a damaged right lower canine tooth, both excavated from deposits in Kuruwita, Sri Lanka. He called it "narrower and more elongate" but otherwise failed to distinguish P. l. sinhaleyus from other lion subspecies. A subsequent study of felid fossils from the Kuruwita deposits in 2005 described the fossils in further detail but only assigned them to P. leo.[28][29]

Evolution

Skull of an American lion on display at the National Museum of Natural History

  Panthera spelaea
  Panthera atrox
  Panthera leo

Maximal range of the modern lion
and its prehistoric relatives
in the late Pleistocene
The Panthera lineage is estimated to have genetically diverged from the common ancestor of the Felidae around 10.8 million years ago.[30] Hybridisation between lion and snow leopard ancestors possibly continued until about 2.1 million years ago.[6] The lion-leopard clade was distributed in the Asian and African Palearctic since at least the early Pliocene.[31] The earliest fossils recognisable as lions were found at Olduvai Gorge in Tanzania and are estimated to be up to 2 million years old.[32] Lions first dispersed from Africa into Eurasia around 1 million years ago, giving rise to the cave lion lineage, which is now regarded as a distinct species from the modern lion.[33]

Estimates for the divergence time between the modern and cave lion lineages range from 500,000[17] to 1.9 million years ago.[33] Genetic analysis of the nuclear genome of several cave lion specimens and historical lion specimens indicates that there was limited gene flow (less than 5% of total genome) between them, as some Late Pleistocene cave lion specimens show up to 3.2%4.4% introgressed ancestry from modern lions, with this modern lion ancestry apparently most closely related to the recently extinct populations of the Asiatic lion found in West Asia.[33] The Eurasian cave and American lions became extinct at the end of the last glacial period as part of the end-Pleistocene extinction event.[24][34][35] The modern lion was probably widely distributed in Africa during the Middle Pleistocene and started to diverge in sub-Saharan Africa during the Late Pleistocene. Lion populations in East and Southern Africa became separated from populations in West and North Africa when the equatorial rainforest expanded 183,500 to 81,800 years ago.[36] They shared a common ancestor probably between 98,000 and 52,000 years ago.[17] Due to the expansion of the Sahara between 83,100 and 26,600 years ago, lion populations in West and North Africa became separated. As the rainforest decreased and thus gave rise to more open habitats, lions moved from West to Central Africa. Lions from North Africa dispersed to southern Europe and Asia between 38,800 and 8,300 years ago.[36]

The extinction of lions in southern Europe, North Africa, and the Middle East interrupted gene flow between lion populations in Asia and Africa. Genetic evidence revealed numerous mutations in lion samples from East and Southern Africa, which indicates that this group has a longer evolutionary history than genetically less diverse lion samples from Asia and West and Central Africa.[37] A whole genome-wide sequence of lion samples showed that samples from West Africa shared alleles with samples from Southern Africa, and samples from Central Africa shared alleles with samples from Asia. This phenomenon indicates that Central Africa was a melting pot of lion populations after they had become isolated, possibly migrating through corridors in the Nile Basin during the early Holocene.[17]

Hybrids
Further information: Panthera hybrid
In zoos, lions have been bred with tigers to create hybrids for the curiosity of visitors or for scientific purposes.[38][39] The liger is bigger than a lion and a tiger, whereas most tigons are relatively small compared to their parents because of reciprocal gene effects.[40][41] The leopon is a hybrid between a lion and leopard.[42]

Description

A tuft at the end of the tail is a distinct characteristic of the lion.

Skeleton
The lion is a muscular, broad-chested cat with a short, rounded head, a reduced neck, and round ears; males have broader heads. The fur varies in colour from light buff to silvery grey, yellowish red, and dark brown. The colours of the underparts are generally lighter. A newborn lion has dark spots, which fade as the cub reaches adulthood, although faint spots may still be seen on the legs and underparts.[43][44] The tail of all lions ends in a dark, hairy tuft that, in some lions, conceals an approximately 5 mm (0.20 in)-long, hard "spine" or "spur" composed of dermal papillae.[45] The functions of the spur are unknown. The tuft is absent at birth, develops at around 5+1⁄2 months of age, and is readily identifiable at the age of seven months.[46]

Skulls of male lions are 321.0401.0 mm (12.6415.79 in) long, with a condylobasal length of 309.0348.0 mm (12.1713.70 in) and a zygomatic width of 222.0256.0 mm (8.7410.08 in); female skulls measure 292.0333.0 mm (11.5013.11 in), with a condylobasal length of 263.0291.0 mm (10.3511.46 in) and a zygomatic width of 188.0212.0 mm (7.408.35 in).[47][48] The frontal region is usually more depressed and flattened and has a slightly shorter postorbital region and broader nasal openings than those of the tiger. Due to the amount of skull variation in the two species, usually only the structure of the lower jaw can be used as a reliable indicator of species.[49]

The skeletal muscles of the lion make up 58.8 of its body weight and represent the highest percentage of muscles among mammals.[50][51] The lion has a high concentration of fast twitch muscle fibres, giving them quick bursts of speed but less stamina.[52][53]

Size
Among felids, the lion is second only to the tiger in size.[44] The size and weight of adult lions vary across their range and habitats.[54][55][56][57] Accounts of a few individuals that were larger than average exist from Africa and Asia.[43][58][59][60]

Average	Female lions	Male lions
Head-and-body length	160184 cm (6372 in)[61]	184208 cm (7282 in)[61]
Tail length	7289.5 cm (28.335.2 in)[61]	82.593.5 cm (32.536.8 in)[61]
Weight	118.37143.52 kg (261.0316.4 lb) in Southern Africa[54]
119.5 kg (263 lb) in East Africa[54]
110120 kg (240260 lb) in India[55]	186.55225 kg (411.3496.0 lb) in Southern Africa[54]
174.9 kg (386 lb) in East Africa[54]
160190 kg (350420 lb) in India[55]
Mane

A six-year-old male in Phinda Private Game Reserve

Young male in Pendjari National Park
The male lion's mane is the most recognisable feature of the species.[8] It may have evolved around 320,000190,000 years ago.[62] It grows downwards and backward, covering most of the head, neck, shoulders, and chest. The mane is typically brownish and tinged with yellow, rust, and black hairs.[44] Mutations in the genes microphthalmia-associated transcription factor and tyrosinase are possibly responsible for the colour of manes.[63][64] It starts growing when lions enter adolescence, when testosterone levels increase, and reach their full size at around four years old.[65] Cool ambient temperatures in European and North American zoos may result in a heavier mane.[66] On average, Asiatic lions have sparser manes than African lions.[67][page needed]

This feature likely evolved to signal the fitness of males to females. Males with darker manes appear to have greater reproductive success and are more likely to remain in a pride for longer. They have longer and thicker hair and higher testosterone levels, but they are also more vulnerable to heat stress.[68][69] The core body temperature does apparently not increase regardless of sex, season, feeding time, length and colour of mane, but only surface temperature is affected.[70] Unlike in other felid species, female lions consistently interact with multiple males at once.[71] Another hypothesis suggests that the mane also serves to protect the neck in fights, but this is disputed.[72][73] During fights, including those involving maneless females and adolescents, the neck is not targeted as much as the face, back, and hindquarters. Injured lions also begin to lose their manes.[74]

Almost all male lions in Pendjari National Park are either maneless or have very short manes.[75] Maneless lions have also been reported in Senegal, in Sudan's Dinder National Park and in Tsavo East National Park, Kenya.[76] Castrated lions often have little to no mane because the removal of the gonads inhibits testosterone production.[77] Lionesses rarely have manes.[78][79] Increased testosterone may be the cause of maned lionesses reported in northern Botswana.[80]

Colour variation
Further information: White lion
The white lion is a rare morph with a genetic condition called leucism, which is caused by a double recessive allele. It is not albino; it has normal pigmentation in the eyes and skin. White lions have occasionally been encountered in and around Kruger National Park and the adjacent Timbavati Private Game Reserve in eastern South Africa. They were removed from the wild in the 1970s, thus decreasing the white lion gene pool. Nevertheless, 17 births have been recorded in five prides between 2007 and 2015.[81] White lions are selected for breeding in captivity.[82] They have reportedly been bred in camps in South Africa for use as trophies to be killed during canned hunts.[83]

Distribution and habitat

Lion in Gir National Park, India
African lions live in scattered populations across sub-Saharan Africa. The lion prefers grassy plains and savannahs, scrub bordering rivers, and open woodlands with bushes. It rarely enters closed forests. On Mount Elgon, the lion has been recorded up to an elevation of 3,600 m (11,800 ft) and close to the snow line on Mount Kenya.[43] Savannahs with an annual rainfall of 300 to 1,500 mm (12 to 59 in) make up the majority of lion habitat in Africa, estimated at 3,390,821 km2 (1,309,203 sq mi) at most. Still, remnant populations are also present in tropical moist forests in West Africa and montane forests in East Africa.[84] The Asiatic lion now survives only in and around Gir National Park in Gujarat, western India. Its habitat is a mixture of dry savannah forest and very dry, deciduous scrub forest.[9]

Historical range
See also: History of lions in Europe
In Africa, the range of the lion originally spanned most of the central African rainforest zone and the Sahara desert.[85] In the 1960s, it became extinct in North Africa, except in the southern part of Sudan.[86][84][87]

During the mid-Holocene, around 8,000-6,000 years ago, the range of lions expanded into Southeastern and Eastern Europe, partially re-occupying the range of the now extinct cave lion.[88] In Hungary, the modern lion was present from about 4,500 to 3,200 years Before Present.[89] In Ukraine, the modern lion was present from about 6,400 to 2,000 years Before Present.[88] In Greece, it was common, as reported by Herodotus in 480 BC; it was considered rare by 300 BC and extirpated by AD 100.[43]

In Asia, the lion once ranged in regions where climatic conditions supported an abundance of prey.[90] It was present in the Caucasus until the 10th century.[47] It lived in the Levant until the Middle Ages and in Southwest Asia until the late 19th century. By the late 19th century, it had been extirpated in most of Turkey.[91] The last live lion in Iran was sighted in 1942, about 65 km (40 mi) northwest of Dezful,[92] although the corpse of a lioness was found on the banks of the Karun river in Khuzestan province in 1944.[93] It once ranged from Sind and Punjab in Pakistan to Bengal and the Narmada River in central India.[94]

Behaviour and ecology
Lions spend much of their time resting; they are inactive for about twenty hours per day.[95] Although lions can be active at any time, their activity generally peaks after dusk with a period of socialising, grooming, and defecating. Intermittent bursts of activity continue until dawn, when hunting most often takes place. They spend an average of two hours a day walking and fifty minutes eating.[96]

Group organisation

Lion pride in Etosha National Park

A lioness (left) and two males in the Masai Mara
The lion is the most social of all wild felid species, living in groups of related individuals with their offspring. Such a group is called a "pride". Groups of male lions are called "coalitions".[97] Females form the stable social unit in a pride and do not tolerate outside females.[98] The majority of females remain in their birth prides while all males and some females disperse.[99] The average pride consists of around 15 lions, including several adult females and up to four males and their cubs of both sexes. Large prides of up to 30 individuals have been observed.[100] The sole exception to this pattern is the Tsavo lion pride that always had only one adult male.[101] Prides act as fissionfusion societies, and members split into subgroups that keep in contact with roars.[102]

Nomadic lions range widely and move around sporadically, either in pairs or alone.[97] Pairs are more frequent among related males. A lion may switch lifestyles; nomads can become residents and vice versa.[103] Interactions between prides and nomads tend to be hostile, although pride females in estrus allow nomadic males to approach them.[104] Males spend years in a nomadic phase before gaining residence in a pride.[105] A study undertaken in the Serengeti National Park revealed that nomadic coalitions gain residency at between 3.5 and 7.3 years of age.[106] In Kruger National Park, dispersing male lions move more than 25 km (16 mi) away from their natal pride in search of their own territory. Female lions stay closer to their natal pride. Therefore, female lions in an area are more closely related to each other than male lions in the same area.[107]

The evolution of sociability in lions was likely driven both by high population density and the clumped resources of savannah habitats. The larger the pride, the more high-quality territory they can defend; "hotspots" are near river confluences, where they have optimal access to water, prey, and vegetation cover.[108][109] A study on three lion prides in a Zimbabwean wildlife reserve revealed that the dominant pride of 12 lions had the shortest average distance to water and the smallest home range of 130.35 km2 (50.33 sq mi); the smallest pride of four lions had the longest average distance to water and the largest home range of 174.6 km2 (67.4 sq mi).[110]

The area occupied by a pride is called a "pride area," whereas that occupied by a nomad is a "range".[97] Males associated with a pride patrol the fringes.[44] Both males and females defend the pride against intruders, but the male lion is better-suited for this purpose due to its stockier, more powerful build. Some individuals consistently lead the defence against intruders, while others lag.[111] Lions tend to assume specific roles in the pride; slower-moving individuals may provide other valuable services to the group.[112] Alternatively, there may be rewards associated with being a leader that fends off intruders; the rank of lionesses in the pride is reflected in these responses.[113] The male or males associated with the pride must defend their relationship with the pride from outside males who may attempt to usurp them.[103]
"""

vector=embedding_model.encode(text)

print(f"Running on: {embedding_model.device}")
print("Length : ",len(vector))
print("="*40)
print(vector)

