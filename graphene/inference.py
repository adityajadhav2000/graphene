import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from graphene.generation import generate
from graphene.model_loader import load_model

model_id = "Qwen/Qwen3-0.6B"
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.bfloat16 if device != "cpu" else torch.float16

tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

prompts = [
    """You are an expert historiographer, comparative world historian, and primary-source analyst specializing in long-horizon structural history, institutional evolution, material culture, and cross-civilizational exchange. Your task is to produce a rigorous, multi-dimensional historical analysis examining how human societies construct, maintain, reform, and lose institutional legitimacy across eras of technological, environmental, and geopolitical disruption.

### Context and Analytical Framework
Throughout human history, states, empires, city-states, confederations, and transnational networks have faced recurring structural pressures: demographic expansion and contraction, climatic anomalies, ecological exhaustion, monetary debasement, administrative overreach, ideological fragmentation, and military competition. While popular narratives often reduce historical turning points to the decisions of individual rulers or the outcomes of decisive battles, deeper historical inquiry reveals that political outcomes are shaped by the interplay among material constraints, fiscal capacity, information networks, legal traditions, and shared moral economies.

To make this analysis concrete rather than abstract, anchor your investigation in a comparative examination of **four distinct historical eras and regions**, ensuring each case illuminates different mechanisms of institutional resilience and institutional breakdown:

1. **Late Bronze Age Collapse and Eastern Mediterranean Interdependence (c. 1300–1150 BCE):**
   Examine the palace-centered redistributive economies of the Mycenaean polities, the Hittite Empire, Ugarit, and New Kingdom Egypt. Analyze how tightly coupled diplomatic, dynastic, and long-distance bronze-trade networks created both unprecedented wealth and systemic fragility. Address the converging roles of prolonged drought, seismic activity, maritime raiding ("Sea Peoples"), internal peasant flight, and rigid palatial bureaucracy in triggering rapid de-urbanization, the loss of linear scripts in parts of the Aegean, and the subsequent emergence of decentralized Iron Age societies.

2. **The Transition from the Roman Republic to the Principate and Late Antique Transformation (c. 133 BCE–476 CE):**
   Trace how imperial expansion across the Mediterranean undermined the agrarian citizen-soldier foundation of the Roman Republic. Evaluate the structural effects of latifundia land consolidation, slave-labor inflows, provincial tax farming, professionalized armies loyal to charismatic commanders, and the breakdown of senatorial consensus from the Gracchan reforms through Augustus. Extend this institutional lens into the third- and fourth-century crises—currency debasement, Diocletian's administrative partitioning, the shift of imperial capitals, and the integration of foederati—to explain why the Western imperial apparatus fragmented while the Eastern Mediterranean core endured as the Byzantine state.

3. **Song Dynasty Commercial Revolution, Fiscal Innovation, and Geopolitical Vulnerability (960–1279 CE):**
   Investigate the economic, technological, and social transformation of Northern and Southern Song China. Analyze wet-rice agricultural intensification, proto-industrial iron and coal output, woodblock printing, maritime trade expansion, and the world's earliest state-issued paper currency (*jiaozi* and *huizi*). Contrast this extraordinary commercial dynamism and civil-service meritocracy against the Song state's structural vulnerabilities: chronic military expenditure along the northern frontier against the Liao, Western Xia, Jin, and Mongol polities; the political polarization surrounding Wang Anshi's New Policies; and the tension between civilian oversight and military effectiveness.

4. **The Early Modern Atlantic World, the Columbian Exchange, and the Fiscal-Military State (c. 1492–1789 CE):**
   Examine how oceanic navigation, American silver flows (especially from Potosí and Zacatecas), plantation monoculture, and the transatlantic slave trade reshaped global economic gravity. Analyze how European states competed through military revolution innovations—gunpowder artillery, trace italienne fortifications, standing navies, and sovereign debt instruments—while simultaneously triggering price inflation, indigenous demographic catastrophe in the Americas, ecological transformation across four continents, and Enlightenment critiques of absolutism and mercantilism.

---

### Core Questions to Address
Organize your response into clearly structured analytical sections that directly answer each of the following questions across the four historical cases:

#### 1. Legitimacy, Ideology, and Social Contracts
* How did ruling elites in each era justify authority to both subordinate populations and rival elites?
* Compare sacred kingship, cosmic mandate, civic constitutionalism, bureaucratic meritocracy, and early modern dynastic/mercantilist sovereignty.
* Under what specific conditions did those ideological frameworks lose persuasive force among soldiers, taxpayers, merchants, or provincial administrators?

#### 2. Fiscal Capacity, Resource Extraction, and Economic Complexity
* How did each polity extract revenue, mobilize labor, and finance infrastructure or warfare?
* Contrast palace redistribution, Roman tribute and coinage, Song commercial taxation and paper credit, and early modern customs duties, monopolies, and public debt.
* When does economic specialization or monetary innovation strengthen state resilience, and when does it introduce cascading systemic risk?

#### 3. Information Flows, Literacy, and Administrative Reach
* How did technologies of record-keeping and communication—cuneiform diplomatic archives, Roman roads and legal codices, Song print culture and civil examinations, and early modern print networks and oceanic shipping—shape the central state's ability to monitor peripheries?
* What happened when the speed of crisis outpaced the speed of administrative reporting and decision-making?

#### 4. Environmental Shocks, Epidemiology, and Material Constraints
* Assess the role of climate variability, soil depletion, deforestation, famine, and epidemic disease as historical agents rather than passive background scenery.
* How did societies interpret environmental crises through religious, philosophical, or scientific lenses, and how did those interpretations shape policy responses?

#### 5. Historiographical Debates and Evidentiary Limitations
* Identify at least **two major scholarly debates** surrounding these periods (for example: catastrophist versus gradualist models of the Late Bronze Age collapse; Edward Gibbon's moral-political decline thesis versus Peter Brown's Late Antiquity transformation model; the "Needham Question" regarding Song China's technological trajectory; or the Kenneth Pomeranz "Great Divergence" debate).
* Explain how different types of primary evidence—archaeological stratigraphy, paleoclimate proxies (ice cores, speleothems, pollen records), epigraphy, numismatics, tax registers, and elite chronicles—confirm, complicate, or overturn traditional narrative histories.

---

### Methodological and Stylistic Requirements
* **Analytical Precision:** Avoid teleological framing (do not treat historical outcomes as inevitable). Highlight contingency, counterfactual turning points, and the lived agency of non-elite actors alongside rulers.
* **Comparative Synthesis:** Do not treat the four eras as isolated encyclopedic summaries. Explicitly cross-reference patterns, contrasts, and structural parallels across centuries and regions throughout every section.
* **Primary-Source Grounding:** Reference concrete historical artifacts, texts, institutions, and archaeological findings (e.g., the Amarna Letters, the Res Gestae Divi Augusti, the Edict on Maximum Prices, Shen Kuo's *Dream Pool Essays*, the *Qingming Scroll*, or sixteenth-century Spanish *relaciones*) to substantiate claims.
* **Clarity of Structure:** Use clear thematic headings, concise analytical topic sentences, and a concluding comparative synthesis matrix (formatted as a structured table) comparing all four eras across Legitimacy Mechanism, Fiscal Base, Primary Vulnerability, Communication Medium, and Post-Crisis Trajectory.
* **Tone and Depth:** Write at the level of an advanced graduate seminar in comparative world history—nuanced, evidence-driven, conceptually rigorous, and accessible without sacrificing scholarly depth.

---

### Deliverable Specification
Produce a comprehensive, cohesive essay of approximately 2,500 to 3,500 words followed by the comparative synthesis matrix and a brief annotated bibliography of ten foundational primary and secondary works relevant to the themes discussed. Ensure every section builds logically toward an overarching thesis about the relationship between institutional adaptability and historical survival."""
]


max_new_tokens = 128
model = load_model(model_id, device=device, dtype=dtype)

inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
generated_tokens, metrics = generate(
    model, inputs,
    max_new_tokens=max_new_tokens,
    device=device
)

# Decode generated tokens
completions = tokenizer.batch_decode(
    generated_tokens,
    skip_special_tokens=True
)

for prompt, completion in zip(prompts, completions):
    print("PROMPT:", prompt)
    print("COMPLETION:", completion)
    print("-" * 50)

# Print metrics after all completions
metrics.report()