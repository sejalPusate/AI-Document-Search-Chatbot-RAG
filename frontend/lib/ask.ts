export interface Citation {
  citation_id: number;
  document_id: number;
  filename: string;
  page_number: number | null;
  chunk_index: number;
  excerpt: string;
  similarity_score: number;
}

export interface AskResponse {
  answer: string;
  sources: string[];
  citations: Citation[];
  citation_status:
    "cited" | "insufficient" | "missing" | "malformed" | "unsupported";
}

const policies = [
  {
    match: /\b(leave|vacation|pto|holidays?)\b/i,
    filename: "Employee Handbook.pdf",
    page: 6,
    excerpt:
      "Employees receive 25 paid annual leave days per calendar year. Vacation requests must be approved by the employee’s manager.",
    answer:
      "Employees receive **25 paid annual leave days** per calendar year. Your manager must approve vacation requests.",
  },
  {
    match: /\b(remote|home|hybrid|wfh)\b/i,
    filename: "Remote Work Policy.pdf",
    page: 2,
    excerpt:
      "Employees may work from home up to three days per week with manager approval. Team members must be available during core hours from 10 AM to 3 PM.",
    answer:
      "With manager approval, you can work from home **up to three days a week**. Stay available from 10 AM to 3 PM.",
  },
  {
    match: /\b(expenses?|claims?|reimbursements?|receipts?)\b/i,
    filename: "Expense Guidelines.pdf",
    page: 4,
    excerpt:
      "Expense claims must be submitted within 30 days of the purchase. Employees must attach itemized receipts and obtain manager approval for reimbursement.",
    answer:
      "Submit your claim **within 30 days of purchase** with itemized receipts and manager approval.",
  },
  {
    match: /\b(security|mfa|authentication|passwords?|phishing)\b/i,
    filename: "IT Security.txt",
    page: null,
    excerpt:
      "Multi-factor authentication is mandatory for all corporate accounts. Employees must use a password manager and report suspected phishing to IT immediately.",
    answer:
      "Enable **multi-factor authentication** on every corporate account, use a password manager and immediately report suspected phishing to IT.",
  },
];

// Local synthetic fixtures only. No request or conversation data leaves the tab.
export async function ask({
  question,
}: {
  question: string;
}): Promise<AskResponse> {
  await new Promise((resolve) => setTimeout(resolve, 750));
  const input = question.trim();
  if (input === "/error") throw new Error("Simulated failure");
  for (const status of ["missing", "malformed", "unsupported"] as const) {
    if (input === "/" + status)
      return {
        answer: "The answer could not be supported with valid citations.",
        citation_status: status,
        citations: [],
        sources: [],
      };
  }
  const matches = policies.filter((policy) => policy.match.test(input));
  const citations = matches.map((policy, index) => ({
    citation_id: index + 1,
    document_id: policies.indexOf(policy) + 1,
    filename: policy.filename,
    page_number: policy.page,
    excerpt: policy.excerpt,
    chunk_index: 0,
    similarity_score: 0.88 - index * 0.04,
  }));
  return {
    answer: matches.length
      ? matches
          .map((policy, i) => policy.answer + " [" + (i + 1) + "]")
          .join("\n\n")
      : "The provided enterprise knowledge does not contain enough information to answer this question.",
    sources: citations.map((c) => c.excerpt),
    citations,
    citation_status: matches.length ? "cited" : "insufficient",
  };
}
