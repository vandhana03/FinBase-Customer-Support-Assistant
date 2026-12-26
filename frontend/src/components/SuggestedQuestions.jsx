const CATEGORIES = [
  {
    title: "Fixed Deposits",
    subtitle: "Interest rates and maturity",
    question: "What is the interest rate for senior citizens on a 1-year Fixed Deposit?",
  },
  {
    title: "Payments & UPI",
    subtitle: "Limits and auto-reversal",
    question: "What happens when a UPI payment fails after the amount is debited?",
  },
  {
    title: "Credit Cards",
    subtitle: "Fees and rewards",
    question: "What are the annual fees and cashback benefits on FinBase credit cards?",
  },
  {
    title: "Savings Accounts",
    subtitle: "Balance and interest slabs",
    question: "Is the FinBase Digital Savings Account a zero balance account?",
  },
  {
    title: "Personal Loans",
    subtitle: "EMI and foreclosure",
    question: "What is the foreclosure charge if I close my personal loan within 18 months?",
  },
  {
    title: "KYC & Security",
    subtitle: "Verification and fraud",
    question: "What documents are required for Video KYC?",
  },
];

export default function SuggestedQuestions({ onSelectQuestion }) {
  return (
    <section className="welcome-section">
      <h2>How can we help you?</h2>
      <p className="welcome-text">
        Ask questions about FinBase&apos;s financial products and policies. Answers are
        grounded strictly in the official knowledge base with source citations.
      </p>

      <div className="category-grid">
        {CATEGORIES.map((item) => (
          <button
            key={item.title}
            type="button"
            className="category-card"
            onClick={() => onSelectQuestion(item.question)}
          >
            <span className="category-title">{item.title}</span>
            <span className="category-subtitle">{item.subtitle}</span>
          </button>
        ))}
      </div>
    </section>
  );
}
