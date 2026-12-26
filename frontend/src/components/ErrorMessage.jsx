export default function ErrorMessage({ message, onDismiss }) {
  if (!message) {
    return null;
  }

  return (
    <div className="error-banner" role="alert">
      <span>{message}</span>
      <button type="button" className="error-close" onClick={onDismiss}>
        &times;
      </button>
    </div>
  );
}
