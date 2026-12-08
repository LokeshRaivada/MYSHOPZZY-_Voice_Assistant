/**
 * SAMPLE DEMONSTRATION DATA ONLY
 * ---------------------------------------------------------------------------
 * Strictly isolated from backend API responses (src/services/api.js).
 * All customer names, IDs, phone numbers, call metrics, and transcripts below
 * are synthetic demonstration fixtures for UI preview until FastAPI is connected.
 */

export const DEMO_OVERVIEW_STATS = [
  {
    id: 'total-calls',
    label: 'Total Calls',
    value: '2,846',
    delta: '+14.2%',
    trend: 'up',
    subtext: 'vs. prior 30 days (Demo)',
    accent: 'blue',
  },
  {
    id: 'active-conversations',
    label: 'Active Conversations',
    value: '18',
    delta: '+3 live',
    trend: 'up',
    subtext: 'Simulated active queues',
    accent: 'cyan',
  },
  {
    id: 'resolved-conversations',
    label: 'Resolved Conversations',
    value: '2,491',
    delta: '+16.8%',
    trend: 'up',
    subtext: 'Automated first-call resolution',
    accent: 'emerald',
  },
  {
    id: 'avg-call-duration',
    label: 'Average Call Duration',
    value: '03m 42s',
    delta: '-18s',
    trend: 'up',
    subtext: 'Faster query turnaround',
    accent: 'indigo',
  },
  {
    id: 'ai-resolution-rate',
    label: 'AI Resolution Rate',
    value: '87.5%',
    delta: '+4.1%',
    trend: 'up',
    subtext: 'Target benchmark: 85%',
    accent: 'navy',
  },
];

export const SAMPLE_CONVERSATION_TOPICS = [
  {
    id: 'heits-info',
    topic: 'HEITS Company Information',
    prompt: 'Tell me about HEITS and what your company specializes in.',
    customer: {
      id: 'CUST-DEMO-1042',
      name: 'Aarav Sharma (Demo)',
      phone: '+91 98400 00142',
      status: 'Returning Customer',
      enquiryCategory: 'HEITS Company Information',
      previousSummary:
        'Previously inquired about enterprise digital transformation capabilities and regional support hours.',
    },
    messages: [
      {
        id: 'm1',
        speaker: 'Customer',
        text: 'Hello! Can you tell me more about HEITS and what your team specializes in?',
        timestamp: '10:14 AM',
      },
      {
        id: 'm2',
        speaker: 'HEITS AI',
        text: 'Welcome to HEITS! We are an enterprise technology and AI engineering partner specializing in full-stack web platforms, custom AI voice and RAG assistants, cloud modernization, and scalable software products.',
        timestamp: '10:14 AM',
      },
      {
        id: 'm3',
        speaker: 'Customer',
        text: 'Do you work with mid-size businesses as well as enterprise teams?',
        timestamp: '10:15 AM',
      },
      {
        id: 'm4',
        speaker: 'HEITS AI',
        text: 'Yes, we support both high-growth startups and enterprise organizations with dedicated engineering squads, agile delivery milestones, and ongoing post-launch SLAs.',
        timestamp: '10:15 AM',
      },
    ],
  },
  {
    id: 'web-dev',
    topic: 'Web Development Services',
    prompt: 'What web development technologies and timelines does HEITS offer?',
    customer: {
      id: 'CUST-DEMO-1089',
      name: 'Priya Nair (Demo)',
      phone: '+91 98400 00289',
      status: 'New Customer',
      enquiryCategory: 'Web Development Services',
      previousSummary:
        'First-time visitor exploring a responsive SaaS customer portal built with React and Python.',
    },
    messages: [
      {
        id: 'w1',
        speaker: 'Customer',
        text: 'We need a modern customer portal. What web development services does HEITS provide?',
        timestamp: '11:02 AM',
      },
      {
        id: 'w2',
        speaker: 'HEITS AI',
        text: 'HEITS builds high-performance web applications using React.js, Next.js, TypeScript, and Python FastAPI or Node.js backends. Every project includes responsive UI/UX design, role-based security, and automated CI/CD deployment.',
        timestamp: '11:02 AM',
      },
      {
        id: 'w3',
        speaker: 'Customer',
        text: 'How long does an MVP web portal usually take?',
        timestamp: '11:03 AM',
      },
      {
        id: 'w4',
        speaker: 'HEITS AI',
        text: 'A standard SaaS MVP typically takes 4 to 6 weeks from discovery to production staging, depending on third-party API integrations and compliance needs.',
        timestamp: '11:03 AM',
      },
    ],
  },
  {
    id: 'ai-solutions',
    topic: 'AI & Software Solutions',
    prompt: 'Can HEITS integrate a RAG knowledge assistant into our support desk?',
    customer: {
      id: 'CUST-DEMO-1114',
      name: 'Rohan Deshmukh (Demo)',
      phone: '+91 98400 00314',
      status: 'Returning Customer',
      enquiryCategory: 'AI & Software Solutions',
      previousSummary:
        'Requested architecture overview for PostgreSQL + Redis caching with voice STT/TTS pipelines.',
    },
    messages: [
      {
        id: 'a1',
        speaker: 'Customer',
        text: 'Can HEITS build a custom AI voice assistant connected to our internal PDF manuals?',
        timestamp: '01:20 PM',
      },
      {
        id: 'a2',
        speaker: 'HEITS AI',
        text: 'Absolutely. Our AI Solutions team architects Retrieval-Augmented Generation (RAG) pipelines using FastAPI, vector embeddings for PDF/DOCX documents, Redis session memory, and low-latency Speech-to-Text and Text-to-Speech streaming.',
        timestamp: '01:20 PM',
      },
      {
        id: 'a3',
        speaker: 'Customer',
        text: 'Does it support multilingual customers like English, Telugu, and Hindi?',
        timestamp: '01:21 PM',
      },
      {
        id: 'a4',
        speaker: 'HEITS AI',
        text: 'Yes! Our voice orchestration layer supports multilingual STT/TTS routing across English, Telugu, and Hindi with seamless escalation to human support agents.',
        timestamp: '01:21 PM',
      },
    ],
  },
  {
    id: 'project-enquiries',
    topic: 'Project Enquiries',
    prompt: 'How can I submit a project enquiry and schedule a technical scoping call?',
    customer: {
      id: 'CUST-DEMO-1156',
      name: 'Sneha Reddy (Demo)',
      phone: '+91 98400 00456',
      status: 'New Customer',
      enquiryCategory: 'Project Enquiries',
      previousSummary:
        'New prospect looking for a discovery workshop and proposal estimate for Q1.',
    },
    messages: [
      {
        id: 'p1',
        speaker: 'Customer',
        text: 'How do I start a new project enquiry with HEITS and get a cost estimate?',
        timestamp: '02:45 PM',
      },
      {
        id: 'p2',
        speaker: 'HEITS AI',
        text: 'I can log your project requirements right now—such as target launch window, core features, and preferred tech stack—and schedule a 30-minute scoping session with our Solution Architect.',
        timestamp: '02:45 PM',
      },
    ],
  },
  {
    id: 'contact-info',
    topic: 'Contact Information',
    prompt: 'What are the official contact details and support hours for HEITS?',
    customer: {
      id: 'CUST-DEMO-1190',
      name: 'Vikram Patel (Demo)',
      phone: '+91 98400 00590',
      status: 'Returning Customer',
      enquiryCategory: 'Contact Information',
      previousSummary:
        'Asked for direct engineering support email and business office hours.',
    },
    messages: [
      {
        id: 'c1',
        speaker: 'Customer',
        text: 'Could you share HEITS official contact email and support hours?',
        timestamp: '04:05 PM',
      },
      {
        id: 'c2',
        speaker: 'HEITS AI',
        text: 'You can reach our demo support desk at support@heits-demo.example or sales@heits-demo.example. Our human engineering support hours are Monday to Friday, 9:00 AM – 7:00 PM IST, while the AI Voice Assistant is available 24/7.',
        timestamp: '04:05 PM',
      },
    ],
  },
];

export const DEMO_LIVE_SESSIONS = [
  {
    id: 'LIVE-901',
    customer: {
      id: 'CUST-DEMO-1042',
      name: 'Aarav Sharma (Demo)',
      phone: '+91 98400 00142',
      status: 'Returning Customer',
      enquiryCategory: 'AI & Software Solutions',
      previousSummary: 'Followed up on FastAPI RAG document chunking latency.',
    },
    channel: 'Web Voice Widget (Demo)',
    state: 'Speaking',
    duration: '02:18',
    language: 'English',
    sentiment: 'Positive',
    messages: SAMPLE_CONVERSATION_TOPICS[2].messages,
  },
  {
    id: 'LIVE-902',
    customer: {
      id: 'CUST-DEMO-1089',
      name: 'Priya Nair (Demo)',
      phone: '+91 98400 00289',
      status: 'New Customer',
      enquiryCategory: 'Web Development Services',
      previousSummary: 'First-time enquiry regarding React SaaS dashboard development.',
    },
    channel: 'Web Voice Widget (Demo)',
    state: 'Listening',
    duration: '01:04',
    language: 'English',
    sentiment: 'Neutral',
    messages: SAMPLE_CONVERSATION_TOPICS[1].messages,
  },
  {
    id: 'LIVE-903',
    customer: {
      id: 'CUST-DEMO-1204',
      name: 'Kiran Kumar (Demo)',
      phone: '+91 98400 00604',
      status: 'Returning Customer',
      enquiryCategory: 'Project Enquiries',
      previousSummary: 'Requested Telugu-language voice bot pilot timeline.',
    },
    channel: 'Web Voice Widget (Demo)',
    state: 'Processing',
    duration: '04:31',
    language: 'Telugu',
    sentiment: 'Positive',
    messages: SAMPLE_CONVERSATION_TOPICS[3].messages,
  },
];

export const DEMO_CONVERSATION_HISTORY = [
  {
    id: 'CONV-2026-481',
    customerId: 'CUST-DEMO-1042',
    customerName: 'Aarav Sharma (Demo)',
    date: '2026-12-04 09:42 AM',
    duration: '04m 12s',
    status: 'Resolved',
    category: 'HEITS Company Information',
    language: 'English',
    summary:
      'Explained HEITS core engineering capabilities, agile squad engagement model, and enterprise SLA tiers.',
    transcript: SAMPLE_CONVERSATION_TOPICS[0].messages,
  },
  {
    id: 'CONV-2026-480',
    customerId: 'CUST-DEMO-1089',
    customerName: 'Priya Nair (Demo)',
    date: '2026-12-04 08:15 AM',
    duration: '03m 28s',
    status: 'Resolved',
    category: 'Web Development Services',
    language: 'English',
    summary:
      'Covered React.js + FastAPI stack, 4–6 week MVP timeline, and security compliance checklist.',
    transcript: SAMPLE_CONVERSATION_TOPICS[1].messages,
  },
  {
    id: 'CONV-2026-479',
    customerId: 'CUST-DEMO-1114',
    customerName: 'Rohan Deshmukh (Demo)',
    date: '2026-12-03 05:50 PM',
    duration: '05m 44s',
    status: 'Transferred',
    category: 'AI & Software Solutions',
    language: 'Hindi',
    summary:
      'Discussed custom RAG voice integration with on-premise PostgreSQL; escalated to Solution Architect for VPC sizing.',
    transcript: SAMPLE_CONVERSATION_TOPICS[2].messages,
  },
  {
    id: 'CONV-2026-478',
    customerId: 'CUST-DEMO-1156',
    customerName: 'Sneha Reddy (Demo)',
    date: '2026-12-03 03:18 PM',
    duration: '02m 51s',
    status: 'Resolved',
    category: 'Project Enquiries',
    language: 'Telugu',
    summary:
      'Captured project scoping requirements for Q1 portal modernization and booked discovery slot.',
    transcript: SAMPLE_CONVERSATION_TOPICS[3].messages,
  },
  {
    id: 'CONV-2026-477',
    customerId: 'CUST-DEMO-1190',
    customerName: 'Vikram Patel (Demo)',
    date: '2026-12-02 01:09 PM',
    duration: '01m 46s',
    status: 'Resolved',
    category: 'Contact Information',
    language: 'English',
    summary:
      'Provided official demo contact emails, support hours, and emergency escalation contact policy.',
    transcript: SAMPLE_CONVERSATION_TOPICS[4].messages,
  },
  {
    id: 'CONV-2026-476',
    customerId: 'CUST-DEMO-1228',
    customerName: 'Meera Krishnan (Demo)',
    date: '2026-12-02 10:25 AM',
    duration: '00m 52s',
    status: 'Follow-up',
    category: 'Project Enquiries',
    language: 'English',
    summary:
      'Audio quality drop on caller side; scheduled callback for custom enterprise pricing quote.',
    transcript: SAMPLE_CONVERSATION_TOPICS[3].messages,
  },
];

export const DEMO_CUSTOMERS = [
  {
    id: 'CUST-DEMO-1042',
    name: 'Aarav Sharma (Demo)',
    phone: '+91 98400 00142',
    email: 'aarav.demo@example.com',
    status: 'Returning Customer',
    enquiryCategory: 'HEITS Company Information',
    totalCalls: 5,
    lastContact: '2026-12-04',
    preferredLanguage: 'English',
    previousSummary:
      'Inquired about HEITS AI engineering squads, enterprise SLAs, and multi-region deployment.',
  },
  {
    id: 'CUST-DEMO-1089',
    name: 'Priya Nair (Demo)',
    phone: '+91 98400 00289',
    email: 'priya.demo@example.com',
    status: 'New Customer',
    enquiryCategory: 'Web Development Services',
    totalCalls: 1,
    lastContact: '2026-12-04',
    preferredLanguage: 'English',
    previousSummary:
      'Exploring React.js customer portal architecture and 6-week MVP delivery timeline.',
  },
  {
    id: 'CUST-DEMO-1114',
    name: 'Rohan Deshmukh (Demo)',
    phone: '+91 98400 00314',
    email: 'rohan.demo@example.com',
    status: 'Returning Customer',
    enquiryCategory: 'AI & Software Solutions',
    totalCalls: 4,
    lastContact: '2026-12-03',
    preferredLanguage: 'Hindi',
    previousSummary:
      'Evaluating RAG knowledge retrieval over internal PDF SOPs with Redis conversation memory.',
  },
  {
    id: 'CUST-DEMO-1156',
    name: 'Sneha Reddy (Demo)',
    phone: '+91 98400 00456',
    email: 'sneha.demo@example.com',
    status: 'New Customer',
    enquiryCategory: 'Project Enquiries',
    totalCalls: 2,
    lastContact: '2026-12-03',
    preferredLanguage: 'Telugu',
    previousSummary:
      'Submitted initial scoping brief for a multilingual AI support assistant.',
  },
  {
    id: 'CUST-DEMO-1190',
    name: 'Vikram Patel (Demo)',
    phone: '+91 98400 00590',
    email: 'vikram.demo@example.com',
    status: 'Returning Customer',
    enquiryCategory: 'Contact Information',
    totalCalls: 3,
    lastContact: '2026-12-02',
    preferredLanguage: 'English',
    previousSummary:
      'Requested support desk hours and direct escalation email channels.',
  },
];

export const DEMO_KNOWLEDGE_DOCUMENTS = [
  {
    id: 'DOC-101',
    name: 'HEITS_Company_Profile_2026.pdf',
    type: 'PDF',
    size: '2.4 MB',
    uploadDate: '2026-11-28',
    status: 'Indexed',
    chunks: 48,
  },
  {
    id: 'DOC-102',
    name: 'Web_Development_Service_Catalog.docx',
    type: 'DOCX',
    size: '1.1 MB',
    uploadDate: '2026-11-30',
    status: 'Indexed',
    chunks: 32,
  },
  {
    id: 'DOC-103',
    name: 'AI_Voice_and_RAG_Architecture_FAQ.pdf',
    type: 'PDF',
    size: '3.8 MB',
    uploadDate: '2026-12-01',
    status: 'Indexed',
    chunks: 74,
  },
  {
    id: 'DOC-104',
    name: 'Project_Onboarding_and_Pricing_Guide.docx',
    type: 'DOCX',
    size: '940 KB',
    uploadDate: '2026-12-03',
    status: 'Processing',
    chunks: 19,
  },
  {
    id: 'DOC-105',
    name: 'HEITS_Support_Contact_Directory.pdf',
    type: 'PDF',
    size: '510 KB',
    uploadDate: '2026-12-04',
    status: 'Indexed',
    chunks: 12,
  },
];

export const DEMO_ANALYTICS_DATA = {
  daily: {
    summary: {
      totalCalls: 142,
      resolvedCalls: 124,
      transferredCalls: 18,
      avgDurationSec: 214,
      peakHour: '11:00 AM',
    },
    callVolume: [
      { label: '08 AM', total: 12, resolved: 10, transferred: 2 },
      { label: '10 AM', total: 24, resolved: 21, transferred: 3 },
      { label: '12 PM', total: 31, resolved: 27, transferred: 4 },
      { label: '02 PM', total: 28, resolved: 25, transferred: 3 },
      { label: '04 PM', total: 29, resolved: 25, transferred: 4 },
      { label: '06 PM', total: 18, resolved: 16, transferred: 2 },
    ],
    durationTrend: [
      { label: '08 AM', minutes: 2.9 },
      { label: '10 AM', minutes: 3.4 },
      { label: '12 PM', minutes: 4.1 },
      { label: '02 PM', minutes: 3.6 },
      { label: '04 PM', minutes: 3.8 },
      { label: '06 PM', minutes: 3.1 },
    ],
    categories: [
      { name: 'AI & Software Solutions', count: 46, percentage: 32 },
      { name: 'Web Development Services', count: 38, percentage: 27 },
      { name: 'Project Enquiries', count: 29, percentage: 20 },
      { name: 'HEITS Company Information', count: 18, percentage: 13 },
      { name: 'Contact Information', count: 11, percentage: 8 },
    ],
  },
  weekly: {
    summary: {
      totalCalls: 964,
      resolvedCalls: 844,
      transferredCalls: 120,
      avgDurationSec: 222,
      peakHour: 'Wednesday',
    },
    callVolume: [
      { label: 'Mon', total: 148, resolved: 129, transferred: 19 },
      { label: 'Tue', total: 162, resolved: 142, transferred: 20 },
      { label: 'Wed', total: 184, resolved: 161, transferred: 23 },
      { label: 'Thu', total: 171, resolved: 150, transferred: 21 },
      { label: 'Fri', total: 156, resolved: 137, transferred: 19 },
      { label: 'Sat', total: 88, resolved: 77, transferred: 11 },
      { label: 'Sun', total: 55, resolved: 48, transferred: 7 },
    ],
    durationTrend: [
      { label: 'Mon', minutes: 3.5 },
      { label: 'Tue', minutes: 3.7 },
      { label: 'Wed', minutes: 4.0 },
      { label: 'Thu', minutes: 3.8 },
      { label: 'Fri', minutes: 3.6 },
      { label: 'Sat', minutes: 3.2 },
      { label: 'Sun', minutes: 3.0 },
    ],
    categories: [
      { name: 'AI & Software Solutions', count: 318, percentage: 33 },
      { name: 'Web Development Services', count: 251, percentage: 26 },
      { name: 'Project Enquiries', count: 193, percentage: 20 },
      { name: 'HEITS Company Information', count: 125, percentage: 13 },
      { name: 'Contact Information', count: 77, percentage: 8 },
    ],
  },
};

export const DEFAULT_SETTINGS = {
  aiModel: 'qwen2.5:3b',
  temperature: 0.4,
  maxTokens: 512,
  sttProvider: 'faster-whisper',
  ttsProvider: 'piper',
  voiceProfile: 'en_US-lessac-medium',
  speechRate: 1.0,
  language: 'English',
  memoryEnabled: true,
  memoryWindowTurns: 10,
  redisSessionTtlMins: 30,
  ragTopK: 4,
  humanTransferEnabled: true,
  transferConfidenceThreshold: 0.65,
  escalationQueue: 'HEITS Tier-2 Solutions Desk',
  escalationMessage:
    'I am connecting you to a HEITS human specialist who can review your project details directly.',
};
