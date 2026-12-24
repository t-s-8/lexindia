import React, { useState, useRef, useEffect } from 'react';
import {
  Scale,
  Send,
  AlertTriangle,
  RotateCcw,
  BookOpen,
  FileText,
  ChevronDown,
  ChevronUp,
  CheckCircle2,
  Sparkles,
  ExternalLink,
  ShieldAlert,
  ArrowRight
} from 'lucide-react';

const API_BASE = import.meta.env.VITE_API_BASE ?? '';

const EXAMPLE_QUESTIONS = [
  "Is the right to privacy a fundamental right?",
  "What principles did Maneka Gandhi v. Union of India establish?",
  "How did the Supreme Court rule on Section 66A in Shreya Singhal?"
];

export default function App() {
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);
  const [lastQuestion, setLastQuestion] = useState('');
  const [expandedSources, setExpandedSources] = useState({}); // messageId-sourceIdx -> bool
  const [highlightedSource, setHighlightedSource] = useState(null); // 'msgIndex-sourceIndex'

  const messagesEndRef = useRef(null);
  const textareaRef = useRef(null);

  // Auto-scroll to bottom of messages
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  const handleSend = async (qToSend) => {
    const query = (qToSend || question).trim();
    if (!query || isLoading) return;

    if (query.length > 500) {
      setError("Question exceeds maximum limit of 500 characters.");
      return;
    }

    setError(null);
    setLastQuestion(query);
    setQuestion('');

    const userMessage = {
      id: Date.now().toString(),
      sender: 'user',
      text: query,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    };

    const assistantId = (Date.now() + 1).toString();
    const assistantTimestamp = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

    setMessages((prev) => [
      ...prev,
      userMessage,
      {
        id: assistantId,
        sender: 'assistant',
        answer: '',
        sources: [],
        refused: false,
        citationsValid: null,
        bestDistance: null,
        cached: false,
        directArticle: false,
        isStreaming: true,
        statusStage: 'searching',
        statusMessage: 'Searching the corpus...',
        timestamp: assistantTimestamp,
      },
    ]);
    setIsLoading(true);

    const updateAssistant = (updater) => {
      setMessages((prev) =>
        prev.map((m) => (m.id === assistantId ? updater(m) : m))
      );
    };

    try {
      const response = await fetch(`${API_BASE}/ask`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Accept': 'text/event-stream',
        },
        body: JSON.stringify({ question: query }),
      });

      if (!response.ok) {
        let errorDetail = "Server error occurred.";
        try {
          const errData = await response.json();
          errorDetail = errData.detail || errorDetail;
        } catch {
          errorDetail = `Request failed with status ${response.status} (${response.statusText})`;
        }
        throw new Error(errorDetail);
      }

      const contentType = (response.headers.get('content-type') || '').toLowerCase();

      if (contentType.includes('text/event-stream') && response.body) {
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        let receivedDone = false;

        const handleSseBlock = (block) => {
          const trimmed = block.trim();
          if (!trimmed) return;
          let eventName = 'message';
          const dataLines = [];
          for (const line of trimmed.split('\n')) {
            if (line.startsWith('event:')) {
              eventName = line.slice(6).trim();
            } else if (line.startsWith('data:')) {
              dataLines.push(line.slice(5).trim());
            }
          }
          if (!dataLines.length) return;
          const payload = JSON.parse(dataLines.join('\n'));

          if (eventName === 'status') {
            updateAssistant((m) => ({
              ...m,
              statusStage: payload.stage || m.statusStage,
              statusMessage: payload.message || m.statusMessage,
            }));
          } else if (eventName === 'token') {
            const chunk = payload.text || '';
            if (chunk) {
              updateAssistant((m) => ({
                ...m,
                answer: m.answer + chunk,
                statusStage: null,
              }));
            }
          } else if (eventName === 'done') {
            receivedDone = true;
            updateAssistant((m) => ({
              ...m,
              answer: payload.answer ?? m.answer,
              sources: payload.sources || [],
              refused: !!payload.refused,
              citationsValid: payload.citations_valid,
              bestDistance: payload.best_distance,
              cached: !!payload.cached,
              directArticle: !!payload.direct_article,
              isStreaming: false,
              statusStage: null,
              statusMessage: null,
            }));
          } else if (eventName === 'error') {
            throw new Error(payload.detail || 'Error while streaming answer.');
          }
        };

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const parts = buffer.split('\n\n');
          buffer = parts.pop() || '';
          for (const part of parts) {
            handleSseBlock(part);
          }
        }
        buffer += decoder.decode();
        if (buffer.trim()) {
          handleSseBlock(buffer);
        }
        if (!receivedDone) {
          updateAssistant((m) => ({ ...m, isStreaming: false, statusStage: null }));
        }
      } else {
        const data = await response.json();
        updateAssistant((m) => ({
          ...m,
          answer: data.answer,
          sources: data.sources || [],
          refused: data.refused,
          citationsValid: data.citations_valid,
          bestDistance: data.best_distance,
          cached: !!data.cached,
          directArticle: !!data.direct_article,
          isStreaming: false,
          statusStage: null,
          statusMessage: null,
        }));
      }
    } catch (err) {
      console.error("API Error:", err);
      setMessages((prev) => prev.filter((m) => m.id !== assistantId || m.answer));
      setError(err.message || `Failed to reach LexIndia backend at ${API_BASE || window.location.origin}. Please ensure the server is running.`);
    } finally {
      setIsLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const toggleSourceExpand = (sourceKey) => {
    setExpandedSources((prev) => ({
      ...prev,
      [sourceKey]: !prev[sourceKey],
    }));
  };

  // Scroll to source card and expand it when citation marker is clicked
  const handleCitationClick = (msgId, sourceNum) => {
    const sourceKey = `${msgId}-${sourceNum}`;
    const targetElementId = `source-card-${msgId}-${sourceNum}`;

    // Ensure it is expanded
    setExpandedSources((prev) => ({
      ...prev,
      [sourceKey]: true,
    }));

    // Flash highlight effect
    setHighlightedSource(sourceKey);
    setTimeout(() => {
      setHighlightedSource((curr) => (curr === sourceKey ? null : curr));
    }, 2500);

    // Smooth scroll to the source element
    setTimeout(() => {
      const el = document.getElementById(targetElementId);
      if (el) {
        el.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
    }, 50);
  };

  // Renders markdown-like text with clickable citation badges [1], [2]
  const renderFormattedAnswer = (text, msgId, sources, refused) => {
    if (!text) return null;

    // Split text keeping bracketed citations [1], [2], etc.
    const parts = text.split(/(\[\d+\])/g);

    return (
      <div className="font-editorial text-base sm:text-lg leading-relaxed text-slate-200 whitespace-pre-wrap">
        {parts.map((part, index) => {
          const match = part.match(/^\[(\d+)\]$/);
          if (match) {
            const num = parseInt(match[1], 10);
            const matchedSrc =
              sources?.find((s) => (s.citation_number || 0) === num) ||
              (num >= 1 && num <= (sources?.length || 0) ? sources[num - 1] : null);
            const isValid = !!matchedSrc && !refused;

            return (
              <button
                key={index}
                type="button"
                disabled={!isValid}
                aria-label={isValid ? `View source ${num}: ${matchedSrc?.title}` : `Invalid citation ${num}: not found in retrieved sources`}
                onClick={() => isValid && handleCitationClick(msgId, num)}
                title={isValid ? `View source [${num}]: ${matchedSrc?.title}` : `Invalid citation [${num}] — not found in retrieved sources`}
                className={`inline-flex items-center justify-center px-1.5 py-0.2 mx-0.5 text-xs font-sans font-semibold rounded transition-all duration-150 align-baseline ${
                  isValid
                    ? 'bg-gold-500/20 text-gold-300 border border-gold-500/40 hover:bg-gold-500 hover:text-navy-950 hover:scale-110 transform cursor-pointer shadow-sm'
                    : 'bg-red-950/80 text-red-300 border border-dashed border-red-500/70 cursor-not-allowed line-through decoration-red-400/70'
                }`}
              >
                {isValid ? `[${num}]` : `[${num}!]`}
              </button>
            );
          }
          return <span key={index}>{part}</span>;
        })}
      </div>
    );
  };

  return (
    <div className="min-h-screen bg-navy-950 text-slate-100 flex flex-col font-sans">
      {/* 1. PERMANENT 'NOT LEGAL ADVICE' BANNER */}
      <aside aria-label="Legal disclaimer" className="bg-gradient-to-r from-amber-950/80 via-gold-950/60 to-amber-950/80 border-b border-gold-500/25 px-4 py-2 text-center text-xs sm:text-sm text-gold-200/90 flex items-center justify-center gap-2 sticky top-0 z-50 backdrop-blur-md">
        <ShieldAlert className="w-4 h-4 text-gold-400 flex-shrink-0" />
        <span>
          <strong className="text-gold-300 font-semibold tracking-wide">NOTICE:</strong> LexIndia provides automated research referencing the Constitution of India and landmark Supreme Court records. <span className="underline decoration-gold-500/40 underline-offset-2">Not formal legal advice.</span>
        </span>
      </aside>

      {/* HEADER */}
      <header className="border-b border-navy-800 bg-navy-900/70 backdrop-blur-md px-4 sm:px-6 py-3 sticky top-[37px] z-40">
        <div className="max-w-4xl mx-auto flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-lg bg-gradient-to-br from-gold-500 to-gold-700 p-0.5 shadow-lg shadow-gold-500/10">
              <div className="w-full h-full bg-navy-900 rounded-[7px] flex items-center justify-center">
                <Scale className="w-5 h-5 text-gold-400" />
              </div>
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="font-title text-xl sm:text-2xl font-bold tracking-wider text-gold-300">
                  LEXINDIA
                </h1>
                <span className="text-[10px] tracking-widest uppercase px-1.5 py-0.5 rounded bg-gold-500/10 text-gold-400 border border-gold-500/20 font-mono">
                  v1.0
                </span>
              </div>
              <p className="text-xs text-slate-400 hidden sm:block">
                Constitutional & Supreme Court Legal Intelligence
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 text-xs text-slate-400">
            <span className="inline-block w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
            <span className="hidden sm:inline">ChromaDB Persistent Store</span>
            <span className="sm:hidden">Ready</span>
          </div>
        </div>
      </header>

      {/* MAIN CHAT CONTAINER */}
      <main className="flex-1 max-w-4xl w-full mx-auto p-4 sm:p-6 flex flex-col">
        {/* EMPTY STATE */}
        {messages.length === 0 && (
          <div className="flex-1 flex flex-col items-center justify-center text-center my-auto py-12 px-4">
            <div className="w-16 h-16 rounded-2xl bg-gradient-to-tr from-gold-600/30 to-navy-800 border border-gold-500/30 flex items-center justify-center mb-6 shadow-xl shadow-gold-500/5 glow-gold">
              <Scale className="w-8 h-8 text-gold-400" />
            </div>

            <h2 className="font-title text-2xl sm:text-3xl font-bold text-slate-100 mb-3 tracking-wide">
              Constitutional Intelligence at Your Fingertips
            </h2>
            <p className="text-slate-300 text-sm sm:text-base max-w-lg mb-8 leading-relaxed font-editorial">
              Ask legal questions grounded strictly in the <strong className="text-gold-300 font-semibold">Constitution of India</strong> (450 Articles) and landmark <strong className="text-gold-300 font-semibold">Supreme Court judgments</strong> with verified citations.
            </p>

            {/* 3 EXAMPLE QUESTION CHIPS */}
            <div className="w-full max-w-xl space-y-2.5 text-left">
              <div className="text-xs uppercase tracking-wider font-semibold text-gold-400/80 mb-2 px-1 flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5" />
                <span>Example Legal Inquiries</span>
              </div>
              {EXAMPLE_QUESTIONS.map((q, idx) => (
                <button
                  key={idx}
                  onClick={() => handleSend(q)}
                  className="w-full group text-left px-4 py-3 rounded-xl bg-navy-900/80 hover:bg-navy-800/90 border border-navy-700/80 hover:border-gold-500/40 text-slate-200 text-sm transition-all duration-200 flex items-center justify-between gap-3 shadow-md hover:shadow-gold-500/5"
                >
                  <span className="group-hover:text-gold-200 transition-colors font-medium">
                    {q}
                  </span>
                  <ArrowRight className="w-4 h-4 text-slate-500 group-hover:text-gold-400 group-hover:translate-x-1 transition-all flex-shrink-0" />
                </button>
              ))}
            </div>
          </div>
        )}

        {/* CHAT MESSAGE LIST */}
        {messages.length > 0 && (
          <div className="space-y-6 pb-6">
            {messages.map((msg) => {
              if (msg.sender === 'user') {
                return (
                  <div key={msg.id} className="flex justify-end">
                    <div className="max-w-[85%] sm:max-w-[75%] bg-navy-800/90 border border-navy-700 rounded-2xl rounded-tr-sm px-4 py-3 shadow-lg">
                      <p className="text-slate-100 text-sm sm:text-base leading-relaxed whitespace-pre-wrap">
                        {msg.text}
                      </p>
                      <div className="text-[10px] text-slate-400 text-right mt-1.5 font-mono">
                        {msg.timestamp}
                      </div>
                    </div>
                  </div>
                );
              }

              // Assistant message
              return (
                <div key={msg.id} className="flex flex-col gap-3">
                  <div className="bg-navy-900/90 border border-gold-500/20 rounded-2xl rounded-tl-sm p-5 sm:p-6 shadow-xl relative overflow-hidden">
                    {/* Top Accent bar */}
                    <div className="absolute top-0 left-0 right-0 h-1 bg-gradient-to-r from-gold-600 via-gold-400 to-transparent" />

                    {/* Metadata Header */}
                    <div className="flex flex-wrap items-center justify-between gap-2 mb-4 pb-3 border-b border-navy-800 text-xs">
                      <div className="flex items-center gap-2">
                        <div className="w-6 h-6 rounded bg-gold-500/10 border border-gold-500/30 flex items-center justify-center">
                          <Scale className="w-3.5 h-3.5 text-gold-400" />
                        </div>
                        <span className="font-title font-semibold tracking-wider text-gold-300">
                          LEXINDIA
                        </span>
                      </div>

                      <div className="flex items-center gap-2">
                        {msg.isStreaming && (
                          <span className="inline-flex items-center gap-1.5 text-[11px] font-medium px-2 py-0.5 rounded-full bg-gold-500/10 text-gold-300 border border-gold-500/30">
                            <span className="inline-block w-1.5 h-1.5 rounded-full bg-gold-400 animate-pulse" />
                            {msg.statusMessage || 'Streaming answer...'}
                          </span>
                        )}
                        {!msg.isStreaming && !msg.refused && msg.citationsValid && (
                          <span className="inline-flex items-center gap-1 text-[11px] font-medium px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                            <CheckCircle2 className="w-3 h-3" />
                            Verified Citations
                          </span>
                        )}
                        {!msg.isStreaming && !msg.refused && msg.citationsValid === false && (
                          <span
                            role="status"
                            className="inline-flex items-center gap-1 text-[11px] font-semibold px-2 py-0.5 rounded-full bg-red-500/15 text-red-300 border border-red-500/40"
                          >
                            <AlertTriangle className="w-3 h-3" />
                            Invalid / Missing Citation
                          </span>
                        )}
                        {!msg.isStreaming && msg.refused && (
                          <span className="inline-flex items-center gap-1 text-[11px] font-medium px-2 py-0.5 rounded-full bg-amber-500/10 text-amber-400 border border-amber-500/20">
                            <AlertTriangle className="w-3 h-3" />
                            Source Refusal
                          </span>
                        )}
                        <span className="text-[10px] text-slate-400 font-mono">
                          {msg.timestamp}
                        </span>
                      </div>
                    </div>

                    {/* Invalid Citation Warning Banner */}
                    {!msg.isStreaming && !msg.refused && msg.citationsValid === false && (
                      <div
                        role="alert"
                        className="mb-4 rounded-xl bg-red-950/60 border border-red-500/40 px-3.5 py-2.5 text-xs sm:text-sm text-red-200 flex items-start gap-2"
                      >
                        <AlertTriangle className="w-4 h-4 text-red-400 flex-shrink-0 mt-0.5" />
                        <span>
                          <strong className="text-red-300 font-semibold">Unverified citation detected:</strong>{' '}
                          This answer contains a citation marker that does not match any retrieved source (or is missing citations). Do not treat it as verified.
                        </span>
                      </div>
                    )}

                    {/* Progress State (before first token arrives) or Streamed Answer */}
                    <div className="mb-4">
                      {msg.isStreaming && !msg.answer ? (
                        <div className="flex items-center gap-3 py-2 text-sm text-gold-200/90">
                          <Scale className="w-4 h-4 text-gold-400 animate-spin flex-shrink-0" />
                          <span>{msg.statusMessage || 'Searching the corpus...'}</span>
                        </div>
                      ) : (
                        <>
                          {renderFormattedAnswer(msg.answer, msg.id, msg.sources, msg.refused)}
                          {msg.isStreaming && (
                            <span className="inline-block w-2 h-4 ml-1 align-middle bg-gold-400/80 animate-pulse" aria-hidden="true" />
                          )}
                        </>
                      )}
                    </div>

                    {/* RELEVANT SOURCE CARDS ACCORDION */}
                    {msg.sources && msg.sources.length > 0 && (
                      <div className="mt-6 pt-4 border-t border-navy-800">
                        <div className="flex items-center justify-between mb-3">
                          <h3 className="text-xs font-semibold uppercase tracking-wider text-gold-400 flex items-center gap-1.5">
                            <BookOpen className="w-3.5 h-3.5" />
                            <span>Cited Legal Authorities ({msg.sources.length})</span>
                          </h3>
                          <span className="text-[11px] text-slate-400">
                            Click citation markers <span className="text-gold-300 font-bold">[1]</span> above to view passage
                          </span>
                        </div>

                        <div className="space-y-2.5">
                          {msg.sources.map((src, sIdx) => {
                            const citationNum = src.citation_number || (sIdx + 1);
                            const sourceKey = `${msg.id}-${citationNum}`;
                            const isExpanded = !!expandedSources[sourceKey];
                            const isHighlighted = highlightedSource === sourceKey;
                            const isConstitution = src.metadata?.type === 'constitution';
                            const isCitedInAnswer = (msg.answer || '').includes(`[${citationNum}]`);

                            return (
                              <div
                                key={sIdx}
                                id={`source-card-${msg.id}-${citationNum}`}
                                className={`rounded-xl border transition-all duration-300 ${
                                  isHighlighted
                                    ? 'border-gold-400 bg-gold-950/20 shadow-lg shadow-gold-500/15 ring-2 ring-gold-400/50'
                                    : 'border-navy-700/80 bg-navy-950/70 hover:border-gold-500/30'
                                }`}
                              >
                                {/* Card Header */}
                                <button
                                  onClick={() => toggleSourceExpand(sourceKey)}
                                  className="w-full text-left px-3.5 py-2.5 flex items-center justify-between gap-3 cursor-pointer"
                                >
                                  <div className="flex items-center gap-2.5 min-w-0">
                                    <span className="flex-shrink-0 w-6 h-6 rounded-md bg-gold-500/20 text-gold-300 border border-gold-500/40 text-xs font-bold font-mono flex items-center justify-center">
                                      [{citationNum}]
                                    </span>
                                    <div className="truncate">
                                      <div className="text-sm font-semibold text-slate-200 truncate">
                                        {src.title}
                                      </div>
                                      <div className="text-[11px] text-slate-400 flex items-center gap-2">
                                        <span className={`inline-block px-1.5 py-0.2 rounded text-[10px] uppercase font-semibold ${
                                          isConstitution
                                            ? 'bg-blue-950 text-blue-300 border border-blue-800'
                                            : 'bg-purple-950 text-purple-300 border border-purple-800'
                                        }`}>
                                          {isConstitution ? 'Constitution' : 'Supreme Court'}
                                        </span>
                                        {isCitedInAnswer && (
                                          <span className="inline-block px-1.5 py-0.2 rounded text-[10px] uppercase font-semibold bg-gold-500/15 text-gold-300 border border-gold-500/30">
                                            Cited in Answer
                                          </span>
                                        )}
                                        {src.metadata?.page && (
                                          <span>Page {src.metadata.page}</span>
                                        )}
                                      </div>
                                    </div>
                                  </div>

                                  <div className="text-slate-400 hover:text-gold-300 transition-colors flex-shrink-0">
                                    {isExpanded ? (
                                      <ChevronUp className="w-4 h-4" />
                                    ) : (
                                      <ChevronDown className="w-4 h-4" />
                                    )}
                                  </div>
                                </button>

                                {/* Card Body: Original Passage Text */}
                                {isExpanded && (
                                  <div className="px-3.5 pb-3.5 pt-1 border-t border-navy-800/60 animate-fadeIn">
                                    <div className="bg-navy-900/90 rounded-lg p-3 text-xs sm:text-sm text-slate-300 leading-relaxed font-editorial whitespace-pre-wrap border border-navy-800">
                                      {src.text}
                                    </div>
                                    <div className="text-[10px] text-slate-400 font-mono mt-1.5 text-right">
                                      Identifier: {src.id}
                                    </div>
                                  </div>
                                )}
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              );
            })}

            <div ref={messagesEndRef} />
          </div>
        )}

        {/* FRIENDLY ERROR STATE WITH RETRY BUTTON */}
        {error && (
          <div className="mb-4 bg-red-950/70 border border-red-500/40 rounded-xl p-4 text-red-200 text-sm flex items-start justify-between gap-3 shadow-lg">
            <div className="flex items-start gap-2.5">
              <AlertTriangle className="w-5 h-5 text-red-400 flex-shrink-0 mt-0.5" />
              <div>
                <strong className="font-semibold block text-red-300">Request Error</strong>
                <p className="text-red-200/90 text-xs sm:text-sm mt-0.5">{error}</p>
              </div>
            </div>
            {lastQuestion && (
              <button
                onClick={() => handleSend(lastQuestion)}
                className="px-3 py-1.5 rounded-lg bg-red-900/60 hover:bg-red-800/80 border border-red-500/40 text-red-100 text-xs font-semibold flex items-center gap-1.5 transition-colors cursor-pointer flex-shrink-0"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Retry
              </button>
            )}
          </div>
        )}

        {/* INPUT BOX */}
        <div className="mt-auto pt-3">
          <div className="bg-navy-900/95 border border-navy-700 focus-within:border-gold-500/60 rounded-2xl p-2 sm:p-2.5 shadow-2xl transition-all duration-200 relative">
            <textarea
              ref={textareaRef}
              rows={2}
              maxLength={500}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={isLoading}
              placeholder="Ask a question about the Indian Constitution or landmark judgments..."
              className="w-full bg-transparent text-slate-100 placeholder-slate-400 text-sm sm:text-base resize-none focus:outline-none px-2.5 py-1.5 disabled:opacity-50"
            />

            <div className="flex items-center justify-between pt-1 px-2 border-t border-navy-800/60">
              <div className="text-[11px] text-slate-400 font-mono">
                <span className={question.length > 450 ? 'text-amber-400 font-bold' : ''}>
                  {question.length}
                </span>
                <span className="text-slate-400"> / 500 characters</span>
              </div>

              <div className="flex items-center gap-2">
                <span className="text-[11px] text-slate-400 hidden sm:inline">
                  Press Enter ↵ to search
                </span>
                <button
                  onClick={() => handleSend()}
                  disabled={!question.trim() || isLoading}
                  aria-label="Send question"
                  className="px-3.5 py-2 rounded-xl bg-gradient-to-r from-gold-500 to-gold-600 hover:from-gold-400 hover:to-gold-500 text-navy-950 font-semibold text-xs sm:text-sm flex items-center gap-1.5 transition-all duration-150 disabled:opacity-40 disabled:cursor-not-allowed shadow-md shadow-gold-500/10 cursor-pointer"
                >
                  <span>Inquire</span>
                  <Send className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          </div>
        </div>
      </main>

      {/* FOOTER */}
      <footer className="border-t border-navy-900 py-3 text-center text-xs text-slate-400">
        LexIndia Legal Intelligence Platform &copy; {new Date().getFullYear()} &bull; Grounded on Constitution of India & Supreme Court of India Records
      </footer>
    </div>
  );
}
