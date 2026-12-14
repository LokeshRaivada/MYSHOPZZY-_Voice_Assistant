import React, { useState, useRef, useMemo, useEffect, useCallback } from 'react';
import {
  FileUp,
  FileText,
  FileType2,
  Search,
  Trash2,
  AlertTriangle,
  Info,
  Database,
  Sparkles,
  Eye,
  X,
} from 'lucide-react';
import PaginationBar from '../components/PaginationBar';
import BackendOfflineNotice from '../components/BackendOfflineNotice';
import { knowledgeBaseApi } from '../services/api';

const PAGE_SIZE = 10;

function formatBytes(bytes) {
  if (!bytes) return '0 KB';
  const kb = Math.max(1, Math.round(bytes / 1024));
  return kb >= 1024 ? `${(kb / 1024).toFixed(1)} MB` : `${kb} KB`;
}

function mapApiDoc(doc) {
  return {
    id: doc.id,
    name: doc.name,
    type: doc.file_type,
    size: formatBytes(doc.file_size_bytes),
    uploadDate: (doc.created_at || '').slice(0, 10),
    status: doc.processing_status,
    chunks: doc.chunk_count ?? 0,
  };
}

function getFriendlyStatusMeta(status) {
  const s = String(status || '').toLowerCase();
  if (s === 'indexed') return { cls: 'badge-emerald', label: 'Indexed' };
  if (s === 'processing') return { cls: 'badge-amber', label: 'Processing' };
  if (s === 'empty_text') return { cls: 'badge-amber', label: 'No Text Found' };
  if (s === 'error' || s === 'failed') return { cls: 'badge-rose', label: 'Failed' };
  return { cls: 'badge-blue', label: status || 'Pending' };
}

export function KnowledgeBase({
  searchQuery = '',
  onNotify,
  backendOnline,
  backendError = '',
  retryingConnection = false,
  onRetryConnection,
}) {
  const [documents, setDocuments] = useState([]);
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [isDragOver, setIsDragOver] = useState(false);
  const [localSearch, setLocalSearch] = useState('');
  const [typeFilter, setTypeFilter] = useState('All');
  const [currentPage, setCurrentPage] = useState(1);
  const [docPendingDelete, setDocPendingDelete] = useState(null);

  // Chunk Inspector state
  const [chunksModalDoc, setChunksModalDoc] = useState(null);
  const [docChunks, setDocChunks] = useState([]);
  const [loadingChunks, setLoadingChunks] = useState(false);

  // Knowledge Search Tester state
  const [ragQuery, setRagQuery] = useState('');
  const [ragResults, setRagResults] = useState([]);
  const [ragSearchedCount, setRagSearchedCount] = useState(null);
  const [ragRetrievalMode, setRagRetrievalMode] = useState('');
  const [searchingRag, setSearchingRag] = useState(false);

  const pdfInputRef = useRef(null);
  const docxInputRef = useRef(null);

  const fetchDocuments = useCallback(async () => {
    if (!backendOnline) {
      setDocuments([]);
      return;
    }
    setLoading(true);
    try {
      const res = await knowledgeBaseApi.listDocuments({ limit: 100 });
      setDocuments((res.data?.items || []).map(mapApiDoc));
    } catch (err) {
      onNotify?.(`Could not load documents: ${err.message}`);
    } finally {
      setLoading(false);
    }
  }, [backendOnline, onNotify]);

  useEffect(() => {
    fetchDocuments();
  }, [fetchDocuments]);

  const combinedQuery = (localSearch || searchQuery).trim().toLowerCase();

  const filteredDocs = useMemo(() => {
    return documents.filter((doc) => {
      const matchesType = typeFilter === 'All' || doc.type === typeFilter;
      const matchesQuery =
        !combinedQuery ||
        doc.name.toLowerCase().includes(combinedQuery) ||
        doc.status.toLowerCase().includes(combinedQuery);
      return matchesType && matchesQuery;
    });
  }, [documents, combinedQuery, typeFilter]);

  useEffect(() => {
    setCurrentPage(1);
  }, [combinedQuery, typeFilter]);

  const paginatedDocs = useMemo(() => {
    const start = (currentPage - 1) * PAGE_SIZE;
    return filteredDocs.slice(start, start + PAGE_SIZE);
  }, [filteredDocs, currentPage]);

  const processUploadFile = async (file) => {
    if (!file || !backendOnline) return;

    setUploading(true);
    try {
      const res = await knowledgeBaseApi.uploadDocument(file);
      const created = mapApiDoc(res.data);
      setDocuments((prev) => [created, ...prev]);
      onNotify?.(
        `Uploaded & indexed "${created.name}" (${created.chunks} sections).`
      );
    } catch (err) {
      onNotify?.(
        err.response?.data?.error?.message || `Upload failed: ${err.message}`
      );
    } finally {
      setUploading(false);
    }
  };

  const handleFileSelection = async (event, expectedType) => {
    const file = event.target.files?.[0];
    await processUploadFile(file, expectedType);
    event.target.value = '';
  };

  const handleDropFile = async (event) => {
    event.preventDefault();
    setIsDragOver(false);
    const file = event.dataTransfer?.files?.[0];
    if (!file) return;
    const isPdf = file.name.toLowerCase().endsWith('.pdf');
    await processUploadFile(file, isPdf ? 'PDF' : 'DOCX');
  };

  const handleInspectChunks = async (doc) => {
    setChunksModalDoc(doc);
    setDocChunks([]);
    if (!backendOnline) return;
    setLoadingChunks(true);
    try {
      const res = await knowledgeBaseApi.getChunks(doc.id);
      setDocChunks(res.data?.items || []);
    } catch (err) {
      onNotify?.(`Could not load document sections: ${err.message}`);
    } finally {
      setLoadingChunks(false);
    }
  };

  const handleRagSearch = async (e) => {
    e.preventDefault();
    const q = ragQuery.trim();
    if (!q) return;

    if (!backendOnline) {
      onNotify?.('Connect to backend services to test live document retrieval.');
      return;
    }

    setSearchingRag(true);
    try {
      const res = await knowledgeBaseApi.search(q, 4);
      setRagResults(res.data?.results || []);
      setRagSearchedCount(res.data?.total_chunks_searched ?? 0);
      setRagRetrievalMode(res.data?.retrieval_mode || '');
    } catch (err) {
      onNotify?.(`Search failed: ${err.message}`);
    } finally {
      setSearchingRag(false);
    }
  };

  const confirmDelete = async () => {
    if (!docPendingDelete || !backendOnline) return;
    const target = docPendingDelete;

    try {
      await knowledgeBaseApi.deleteDocument(target.id);
      setDocuments((prev) => prev.filter((d) => d.id !== target.id));
      setDocPendingDelete(null);
      onNotify?.(`Deleted "${target.name}".`);
    } catch (err) {
      onNotify?.(`Delete failed: ${err.message}`);
    }
  };

  if (!backendOnline) {
    return (
      <BackendOfflineNotice
        title="Knowledge base unavailable"
        message={
          backendError ||
          'Start the backend server and PostgreSQL database to upload, index, and search documents.'
        }
        onRetry={onRetryConnection}
        retrying={retryingConnection}
      />
    );
  }

  return (
    <div>
      <div className="demo-banner">
        <div className="demo-banner-left">
          <span className="demo-tag">
            <Info size={12} /> Document Indexing Active
          </span>
          <span>
            Upload MyShopzzy PDF or DOCX documents so MyShopzzy AI can answer pricing, feature, and objection questions accurately.
          </span>
        </div>
      </div>

      <section className="card" style={{ marginBottom: 24 }}>
        <div className="card-header">
          <div className="card-title-group">
            <h2 className="card-title">
              <Database size={18} color="var(--primary)" />
              Knowledge Documents ({documents.length})
            </h2>
            <p className="card-subtitle">
              Company policies, product manuals, and support guides
            </p>
          </div>
        </div>

        {/* Interactive Upload Dropzone */}
        <div
          className={`upload-dropzone ${isDragOver ? 'drag-over' : ''}`}
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragOver(true);
          }}
          onDragLeave={() => setIsDragOver(false)}
          onDrop={handleDropFile}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
            <div className="stat-icon-box blue">
              <FileUp size={18} />
            </div>
            <div>
              <div style={{ fontWeight: 600, fontSize: '0.92rem' }}>
                {uploading ? 'Processing & indexing document...' : 'Upload PDF or Word document'}
              </div>
              <div style={{ fontSize: '0.78rem', color: 'var(--muted)' }}>
                Drag and drop a file here, or choose a format below to extract searchable sections
              </div>
            </div>
          </div>

          <div className="upload-actions-group">
            <input
              ref={pdfInputRef}
              type="file"
              accept=".pdf,application/pdf"
              style={{ display: 'none' }}
              onChange={(e) => handleFileSelection(e, 'PDF')}
            />
            <input
              ref={docxInputRef}
              type="file"
              accept=".docx,.doc,application/vnd.openxmlformats-officedocument.wordprocessingml.document"
              style={{ display: 'none' }}
              onChange={(e) => handleFileSelection(e, 'DOCX')}
            />
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled={uploading}
              onClick={() => pdfInputRef.current?.click()}
            >
              <FileUp size={15} />
              {uploading ? 'Indexing...' : 'Upload PDF'}
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={uploading}
              onClick={() => docxInputRef.current?.click()}
            >
              <FileUp size={15} />
              Upload DOCX
            </button>
          </div>
        </div>

        <div className="card-body" style={{ borderBottom: '1px solid var(--border)' }}>
          <div className="toolbar-row">
            <div className="toolbar-filters">
              <div className="search-box">
                <Search size={16} />
                <input
                  type="search"
                  className="input-control"
                  placeholder="Search documents by name or status..."
                  value={localSearch}
                  onChange={(e) => setLocalSearch(e.target.value)}
                  aria-label="Search knowledge base documents"
                />
              </div>
              <select
                className="select-control"
                style={{ width: 'auto', minWidth: 140 }}
                value={typeFilter}
                onChange={(e) => setTypeFilter(e.target.value)}
                aria-label="Filter by document type"
              >
                <option value="All">All Formats</option>
                <option value="PDF">PDF Only</option>
                <option value="DOCX">DOCX Only</option>
              </select>
            </div>
            <span className="tabular-nums" style={{ fontSize: '0.8rem', color: 'var(--muted)' }}>
              Total Indexed Sections:{' '}
              <strong>
                {documents.reduce((sum, doc) => sum + (doc.chunks || 0), 0)}
              </strong>
            </span>
          </div>
        </div>

        <div className="table-responsive">
          <table className="data-table">
            <thead>
              <tr>
                <th>Document Name</th>
                <th>Format</th>
                <th>Uploaded</th>
                <th>Status</th>
                <th>Sections</th>
                <th style={{ textAlign: 'right' }}>Actions</th>
              </tr>
            </thead>
            <tbody>
              {loading ? (
                Array.from({ length: 4 }).map((_, idx) => (
                  <tr key={idx}>
                    <td colSpan={6}>
                      <div className="skeleton-line" />
                    </td>
                  </tr>
                ))
              ) : filteredDocs.length === 0 ? (
                <tr>
                  <td colSpan={6}>
                    <div className="empty-state">
                      <FileText size={28} color="var(--primary)" />
                      <strong>No documents found</strong>
                      <span>
                        Upload a PDF or DOCX file above so MyShopzzy AI can reference your product knowledge.
                      </span>
                      <button
                        type="button"
                        className="btn btn-primary btn-sm"
                        onClick={() => pdfInputRef.current?.click()}
                      >
                        <FileUp size={14} /> Upload Document
                      </button>
                    </div>
                  </td>
                </tr>
              ) : (
                paginatedDocs.map((doc) => {
                  const isPdf = String(doc.type).toUpperCase() === 'PDF';
                  const statusMeta = getFriendlyStatusMeta(doc.status);
                  return (
                    <tr key={doc.id}>
                      <td>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                          {isPdf ? (
                            <FileText size={18} color="var(--danger)" />
                          ) : (
                            <FileType2 size={18} color="var(--primary)" />
                          )}
                          <div>
                            <div style={{ fontWeight: 600 }}>{doc.name}</div>
                            <div
                              className="tabular-nums"
                              style={{ fontSize: '0.75rem', color: 'var(--muted)' }}
                            >
                              {doc.size}
                            </div>
                          </div>
                        </div>
                      </td>
                      <td>
                        <span className={`badge ${isPdf ? 'badge-rose' : 'badge-blue'}`}>
                          {doc.type}
                        </span>
                      </td>
                      <td className="tabular-nums">{doc.uploadDate}</td>
                      <td>
                        <span className={`badge ${statusMeta.cls}`}>
                          {statusMeta.label}
                        </span>
                      </td>
                      <td className="tabular-nums" style={{ fontWeight: 600 }}>
                        {doc.chunks}
                      </td>
                      <td style={{ textAlign: 'right', whiteSpace: 'nowrap' }}>
                        {backendOnline && (
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            style={{ marginRight: 6 }}
                            onClick={() => handleInspectChunks(doc)}
                          >
                            <Eye size={14} />
                            Inspect
                          </button>
                        )}
                        <button
                          type="button"
                          className="btn btn-danger btn-sm"
                          onClick={() => setDocPendingDelete(doc)}
                        >
                          <Trash2 size={14} />
                          Delete
                        </button>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
        <PaginationBar
          currentPage={currentPage}
          totalItems={filteredDocs.length}
          pageSize={PAGE_SIZE}
          onPageChange={setCurrentPage}
          itemLabel="documents"
        />
      </section>

      {/* Knowledge Retrieval Tester */}
      <section className="card" aria-label="Knowledge Retrieval Tester">
        <div className="card-header">
          <div className="card-title-group">
            <h2 className="card-title">
              <Sparkles size={18} color="var(--accent)" />
              Test Knowledge Search
            </h2>
            <p className="card-subtitle">
              Verify how customer questions match sections in your uploaded files
            </p>
          </div>
          {ragSearchedCount !== null && (
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              {ragRetrievalMode && (
                <span className="badge badge-emerald">
                  {ragRetrievalMode === 'qdrant_hybrid'
                    ? 'Qdrant Vector + Hybrid'
                    : 'Lexical Search'}
                </span>
              )}
              <span className="badge badge-blue tabular-nums">
                Searched {ragSearchedCount} section(s)
              </span>
            </div>
          )}
        </div>
        <div className="card-body">
          <form onSubmit={handleRagSearch} style={{ display: 'flex', gap: 10, marginBottom: 16 }}>
            <input
              type="text"
              className="input-control"
              placeholder="Ask a sample question to preview matched document excerpts..."
              value={ragQuery}
              onChange={(e) => setRagQuery(e.target.value)}
            />
            <button type="submit" className="btn btn-primary" disabled={searchingRag}>
              <Search size={15} />
              {searchingRag ? 'Searching...' : 'Search'}
            </button>
          </form>

          {ragResults.length === 0 ? (
            <p style={{ margin: 0, fontSize: '0.84rem', color: 'var(--muted)' }}>
              {ragSearchedCount === null
                ? 'Enter a question above to inspect matching document excerpts.'
                : 'No matching sections found for that query.'}
            </p>
          ) : (
            <div style={{ display: 'grid', gap: 12 }}>
              {ragResults.map((item) => (
                <div key={item.chunk_id} className="customer-detail-item">
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      gap: 10,
                      marginBottom: 6,
                      flexWrap: 'wrap',
                    }}
                  >
                    <strong style={{ fontSize: '0.84rem' }}>
                      {item.document_name}
                      {item.page_number ? ` · p.${item.page_number}` : ''} · Section #{item.chunk_index}
                    </strong>
                    <span className="badge badge-blue tabular-nums">
                      Score: {item.score} · {item.token_count} words
                    </span>
                  </div>
                  <div style={{ fontSize: '0.84rem', lineHeight: 1.55, color: 'var(--text-secondary)' }}>
                    {item.content}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </section>

      {chunksModalDoc && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Document Sections Modal"
          onClick={() => setChunksModalDoc(null)}
        >
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div>
                <h3 style={{ margin: 0, fontSize: '1rem' }}>
                  Document Sections · {chunksModalDoc.name}
                </h3>
                <div style={{ fontSize: '0.78rem', color: 'var(--muted)' }}>
                  {docChunks.length} indexed section(s)
                </div>
              </div>
              <button
                type="button"
                className="icon-btn"
                onClick={() => setChunksModalDoc(null)}
                aria-label="Close sections modal"
              >
                <X size={18} />
              </button>
            </div>
            <div className="modal-body" style={{ display: 'grid', gap: 10 }}>
              {loadingChunks ? (
                <div style={{ display: 'grid', gap: 10 }}>
                  <div className="skeleton-line" />
                  <div className="skeleton-line" />
                  <div className="skeleton-line sm" />
                </div>
              ) : docChunks.length === 0 ? (
                <p style={{ color: 'var(--muted)' }}>
                  No text sections were extracted for this document.
                </p>
              ) : (
                docChunks.map((chunk) => (
                  <div key={chunk.id} className="customer-detail-item">
                    <div
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        marginBottom: 4,
                        fontSize: '0.75rem',
                        color: 'var(--muted)',
                      }}
                    >
                      <span className="tabular-nums">Section #{chunk.chunk_index}</span>
                      <span className="tabular-nums">{chunk.token_count} words</span>
                    </div>
                    <div style={{ fontSize: '0.84rem', lineHeight: 1.5 }}>{chunk.content}</div>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}

      {docPendingDelete && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Confirm Document Deletion"
          onClick={() => setDocPendingDelete(null)}
        >
          <div className="modal-card modal-sm" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: 8 }}>
                <AlertTriangle size={18} color="var(--danger)" />
                Delete Document
              </h3>
            </div>
            <div className="modal-body">
              <p style={{ margin: 0, fontSize: '0.9rem', lineHeight: 1.55 }}>
                Are you sure you want to delete <strong>{docPendingDelete.name}</strong>?
              </p>
            </div>
            <div className="modal-footer">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setDocPendingDelete(null)}
              >
                Cancel
              </button>
              <button
                type="button"
                className="btn btn-danger-solid btn-sm"
                onClick={confirmDelete}
              >
                Confirm Delete
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default KnowledgeBase;
