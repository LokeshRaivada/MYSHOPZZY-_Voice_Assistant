/**
 * SAMPLE DEMONSTRATION DATA ONLY
 * ---------------------------------------------------------------------------
 * Strictly isolated from backend API responses (src/services/api.js).
 * Used as UI fallback defaults and sample preview structures when offline.
 */

export const DEMO_OVERVIEW_STATS = [
  {
    id: 'total-calls',
    label: 'Total Sales Calls',
    value: '2,846',
    delta: '+14.2%',
    trend: 'up',
    subtext: 'Inbound & Outbound (Sample)',
    accent: 'blue',
  },
  {
    id: 'active-conversations',
    label: 'Active Calls',
    value: '18',
    delta: '+3 live',
    trend: 'up',
    subtext: 'Simulated active queues',
    accent: 'cyan',
  },
  {
    id: 'resolved-conversations',
    label: 'Qualified Leads',
    value: '2,491',
    delta: '+16.8%',
    trend: 'up',
    subtext: 'Hot & Warm prospects',
    accent: 'emerald',
  },
  {
    id: 'avg-call-duration',
    label: 'Average Call Duration',
    value: '03m 42s',
    delta: '-18s',
    trend: 'up',
    subtext: 'Faster discovery turnaround',
    accent: 'indigo',
  },
  {
    id: 'ai-resolution-rate',
    label: 'Hot Lead Rate',
    value: '42.5%',
    delta: '+4.1%',
    trend: 'up',
    subtext: 'Demo & plan requests',
    accent: 'navy',
  },
];

export const SAMPLE_CONVERSATION_TOPICS = [
  {
    id: 'myshopzzy-store',
    topic: 'Online Store & Jewellery Seller',
    prompt: 'Tell me how MyShopzzy helps jewellery sellers move from Instagram DMs to a website.',
    customer: {
      id: 'LEAD-DEMO-1042',
      name: 'Ramesh Verma (Sample)',
      phone: '+91 98400 00142',
      status: 'Returning Customer',
      leadStatus: 'Hot',
      recommendedPlan: 'Pro',
      enquiryCategory: 'Online Store Enquiry',
      previousSummary:
        'Runs 1 gram jewellery business on Instagram; interested in Pro plan (₹1,999/year) and live Monday demo.',
    },
    messages: [
      {
        id: 'm1',
        speaker: 'Customer',
        text: 'Hi! We sell 1 gram jewellery mostly through Instagram. How does MyShopzzy help?',
        timestamp: '10:14 AM',
      },
      {
        id: 'm2',
        speaker: 'MyShopzzy AI',
        text: "That's great! You can continue promoting on Instagram while MyShopzzy gives you a branded online store with up to 10 photos per product, variants, and automatic order and payment tracking in one dashboard.",
        timestamp: '10:14 AM',
      },
    ],
  },
  {
    id: 'myshopzzy-pricing',
    topic: 'Subscription Plans & Pricing',
    prompt: 'What subscription plans does MyShopzzy offer?',
    customer: {
      id: 'LEAD-DEMO-2088',
      name: 'Priya Nair (Sample)',
      phone: '+91 98400 00288',
      status: 'New Customer',
      leadStatus: 'Warm',
      recommendedPlan: 'Advance',
      enquiryCategory: 'Pricing & Plans',
      previousSummary:
        'Asked about Pro (₹1,999/yr), Advance (₹2,999/yr), and International (₹9,599/yr) plans plus POS support.',
    },
    messages: [
      {
        id: 'm3',
        speaker: 'Customer',
        text: 'What are the yearly plans on MyShopzzy?',
        timestamp: '11:02 AM',
      },
      {
        id: 'm4',
        speaker: 'MyShopzzy AI',
        text: 'We offer three yearly plans: Pro at ₹1,999 per year, Advance at ₹2,999 per year, and International at ₹9,599 per year. May I know what type of business you run so I can recommend the right fit?',
        timestamp: '11:02 AM',
      },
    ],
  },
];

export const DEMO_LIVE_SESSIONS = [];
export const DEMO_CONVERSATION_HISTORY = [];
export const DEMO_CUSTOMERS = [];
export const DEMO_KNOWLEDGE_DOCUMENTS = [
  {
    id: 'doc-myshopzzy-kb',
    name: 'MyShopzzy_Knowledge_Base.docx',
    type: 'DOCX',
    size: '45 KB',
    uploadDate: '2026-12-11',
    status: 'Indexed',
    chunks: 67,
  },
];

export const DEMO_ANALYTICS_DATA = {
  daily: {
    summary: { totalCalls: 0, resolvedCalls: 0, transferredCalls: 0, avgDurationSec: 0, peakHour: 'N/A' },
    callVolume: [],
    durationTrend: [],
    categories: [],
  },
  weekly: {
    summary: { totalCalls: 0, resolvedCalls: 0, transferredCalls: 0, avgDurationSec: 0, peakHour: 'N/A' },
    callVolume: [],
    durationTrend: [],
    categories: [],
  },
};

export const DEFAULT_SETTINGS = {
  aiModel: 'gemini-2.5-flash',
  temperature: 0.4,
  maxTokens: 512,
  sttProvider: 'sarvam-saaras-v4',
  ttsProvider: 'sarvam-bulbul-v4-flash',
  voiceProfile: 'sunny_en_social',
  speechPace: 0.98,
  language: 'English',
  memoryEnabled: true,
  memoryWindowTurns: 10,
  redisSessionTtlMins: 30,
  ragTopK: 4,
  humanTransferEnabled: true,
  transferConfidenceThreshold: 0.65,
  escalationQueue: 'MyShopzzy Sales & Onboarding Team',
  escalationMessage:
    'Let me note your requirement and connect you with our MyShopzzy sales team so they can help you directly.',
};
