/**
 * Ready-made source sets for trying Discover. The texts are short and
 * simplified for testing, written for this tool; they are not quotes from real
 * papers, and the drug in "Conflicting evidence" is made up.
 *
 * The GUI has no embedding linker, so a shared entity is named the same way in
 * every source (except in "Same gene, two names", which shows why that matters).
 */
export type Example = {
  id: string
  title: string
  tags: string[]
  /** What the example shows and what to expect; the LLM's wording can vary. */
  description: string
  sources: { name: string; text: string }[]
  maxHops: number
}

export const EXAMPLES: Example[] = [
  {
    id: 'fish-oil',
    title: "Fish oil and Raynaud's disease",
    tags: ['classic', '2 hops', 'effects'],
    description:
      "Swanson's 1986 discovery. Neither text links fish oil to Raynaud's disease; together they suggest fish oil may alleviate it, through blood viscosity and through platelet aggregation. The trial gets study parameters and a higher score.",
    sources: [
      {
        name: 'Nutrition trial',
        text:
          'In a randomized, double-blind, placebo-controlled trial, 120 healthy adults took fish oil for 8 weeks. ' +
          'Fish oil reduced blood viscosity and inhibited platelet aggregation.',
      },
      {
        name: 'Vascular medicine',
        text:
          "High blood viscosity worsens Raynaud's disease. " +
          "Increased platelet aggregation is seen in patients with Raynaud's disease.",
      },
    ],
    maxHops: 2,
  },
  {
    id: 'magnesium',
    title: 'Magnesium and migraine',
    tags: ['classic', 'qualifiers', 'animal study'],
    description:
      'Swanson\'s second discovery. "Low magnesium" becomes magnesium with a ↓ qualifier, so the chain reads: less magnesium, more spreading depression, more migraine. Expect "magnesium may alleviate migraine".',
    sources: [
      {
        name: 'Neurology review',
        text: 'Cortical spreading depression triggers migraine. Vasospasm worsens migraine.',
      },
      {
        name: 'Rat experiment',
        text:
          'In an experiment on 40 rats, low magnesium increased cortical spreading depression. ' +
          'Low magnesium also causes vasospasm.',
      },
    ],
    maxHops: 2,
  },
  {
    id: 'pcsk9',
    title: 'PCSK9 and heart attacks',
    tags: ['3 sources', '3 hops', 'genes'],
    description:
      'A gene, a drug and a disease from three fields. With 3 hops: PCSK9 may worsen atherosclerosis (it removes the receptor that clears LDL cholesterol), and evolocumab may increase the LDL receptor. Compare the scores of the cohort study and the trial.',
    sources: [
      {
        name: 'Liver genetics',
        text:
          'PCSK9 reduces the LDL receptor on the surface of liver cells. ' +
          'The LDL receptor lowers LDL cholesterol by removing it from the blood.',
      },
      {
        name: 'Cohort study',
        text:
          'In a cohort of 12,000 adults followed for 10 years, high LDL cholesterol caused atherosclerosis. ' +
          'Atherosclerosis increases the risk of myocardial infarction.',
      },
      {
        name: 'Drug trial',
        text: 'In a randomized controlled trial of 27,500 patients, evolocumab inhibited PCSK9.',
      },
    ],
    maxHops: 3,
  },
  {
    id: 'bdnf',
    title: 'Exercise, BDNF and depression',
    tags: ['3 sources', 'symmetric relations', 'lifestyle'],
    description:
      '"Associated with reduced …" has no direction, so it fits a chain either way. Expect BDNF may alleviate depression, and exercise and stress acting on neurogenesis through BDNF.',
    sources: [
      {
        name: 'Neurogenetics',
        text:
          'The BDNF gene encodes brain-derived neurotrophic factor. BDNF promotes hippocampal neurogenesis.',
      },
      {
        name: 'Post-mortem study',
        text: 'A post-mortem study of 60 brains found that depression is associated with reduced hippocampal neurogenesis.',
      },
      {
        name: 'Exercise trial',
        text:
          'In a randomized trial, 80 older adults did aerobic exercise for 6 months. Aerobic exercise increased BDNF. ' +
          'Chronic stress reduces BDNF.',
      },
    ],
    maxHops: 2,
  },
  {
    id: 'shapes',
    title: 'Shared targets and common causes',
    tags: ['path shapes', 'no effect'],
    description:
      'Paths that are not chains. Aspirin → platelet aggregation ← clopidogrel is a shared target (both act on the same thing); lung cancer ← smoking → chronic bronchitis is a common cause (one thing acts on both). They link their ends, so they get no "may alleviate" effect.',
    sources: [
      {
        name: 'Cardiology A',
        text: 'Aspirin inhibits platelet aggregation. Smoking causes lung cancer.',
      },
      {
        name: 'Cardiology B',
        text: 'Clopidogrel inhibits platelet aggregation. Smoking causes chronic bronchitis.',
      },
    ],
    maxHops: 2,
  },
  {
    id: 'bottleneck',
    title: 'A bottleneck between two fields',
    tags: ['insights', 'bottleneck', 'consensus'],
    description:
      'Two lipid papers and two Raynaud\'s papers form two dense clusters; one short note on fish oil and blood viscosity is the only link between them. Open Insights: the bottleneck rests on that single source, so the connection between the fields is where evidence is thin. Edges stated by both lipid papers carry a dark "2".',
    sources: [
      {
        name: 'Lipids 1',
        text:
          'Fish oil lowers triglycerides. High triglycerides promote atherosclerosis. ' +
          'Statins reduce LDL cholesterol, and high LDL cholesterol causes atherosclerosis.',
      },
      {
        name: 'Lipids 2',
        text:
          'Fish oil lowers triglycerides. Statins reduce LDL cholesterol. ' +
          'Statins also reduce triglycerides, and fish oil reduces atherosclerosis progression in some studies.',
      },
      {
        name: 'Raynaud 1',
        text:
          'Cold exposure triggers vasospasm. Vasospasm causes Raynaud\'s disease attacks. ' +
          'Nifedipine reduces vasospasm and treats Raynaud\'s disease.',
      },
      {
        name: 'Raynaud 2',
        text:
          'Emotional stress triggers vasospasm. High blood viscosity worsens Raynaud\'s disease. ' +
          'Nifedipine treats Raynaud\'s disease.',
      },
      {
        name: 'Short note',
        text: 'Fish oil reduces blood viscosity.',
      },
    ],
    maxHops: 3,
  },
  {
    id: 'conflict',
    title: 'Conflicting evidence',
    tags: ['disputes', 'strength', 'made-up drug'],
    description:
      'A large trial and a single case report disagree about the same drug. Both claims stay in the graph (the weaker one red and dashed), the trial prevails, and the path through the case report is kept but flagged "contradicted by stronger evidence".',
    sources: [
      {
        name: 'Large trial',
        text:
          'In a randomized, double-blind, placebo-controlled trial, 600 adults with hypertension took AB-101 for one year. ' +
          'AB-101 lowered blood pressure.',
      },
      {
        name: 'Case report',
        text: 'Case report: a 70-year-old woman taking AB-101 developed increased blood pressure.',
      },
      {
        name: 'Textbook',
        text: 'High blood pressure causes stroke.',
      },
    ],
    maxHops: 2,
  },
  {
    id: 'curcumin',
    title: 'Lab work: curcumin and colitis',
    tags: ['in vitro', 'animal study', 'lab parameters'],
    description:
      'A cell experiment and a mouse experiment. The Sources panel shows lab parameters (cell line, dose, replicates, species), and "mice with colitis" keeps only colitis in the graph. Expect curcumin may decrease intestinal inflammation.',
    sources: [
      {
        name: 'Cell experiment',
        text: 'In HeLa cells treated with 10 µM curcumin in three replicates, curcumin inhibited NF-κB.',
      },
      {
        name: 'Mouse experiment',
        text:
          'In an experiment on 24 mice with colitis, NF-κB promoted intestinal inflammation. ' +
          'Intestinal inflammation worsens colitis.',
      },
    ],
    maxHops: 2,
  },
  {
    id: 'vitamin-d',
    title: 'Vitamin D and osteoporosis',
    tags: ['3 hops', 'general text'],
    description:
      'Textbook-style statements with no study parameters (every source scores 1). The new link appears only at the third hop: vitamin D → calcium absorption → bone mineral density → osteoporosis. Expect "vitamin D may alleviate osteoporosis".',
    sources: [
      {
        name: 'Physiology notes',
        text:
          'Vitamin D increases calcium absorption in the intestine. Calcium absorption increases bone mineral density.',
      },
      {
        name: 'Orthopaedics notes',
        text: 'Low bone mineral density causes osteoporosis.',
      },
    ],
    maxHops: 3,
  },
  {
    id: 'names',
    title: 'Same gene, two names',
    tags: ['needs a linker', 'no path expected'],
    description:
      'p53 and TP53 are the same gene, but the GUI matches entities by name only, so no path should be found. Add the embedding linker in the Pipeline tab (with the embeddings extra installed) and run it again to connect them.',
    sources: [
      {
        name: 'Drug screen',
        text: 'Nutlin-3 activates p53.',
      },
      {
        name: 'Cancer biology',
        text: 'TP53 suppresses tumour growth.',
      },
    ],
    maxHops: 2,
  },
]
