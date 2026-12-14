import React, { useState, useMemo, useEffect, useCallback } from 'react';
import { Search, Users, Eye, X, Info, UserPlus, Trash2, AlertTriangle, RefreshCw } from 'lucide-react';
import CustomerPanel from '../components/CustomerPanel';
import PaginationBar from '../components/PaginationBar';
import BackendOfflineNotice from '../components/BackendOfflineNotice';
import { customersApi } from '../services/api';

const PAGE_SIZE = 10;

function mapApiCustomer(c) {
  return {
    id: c.external_id || c.id,
    dbId: c.id,
    name: c.name,
    phone: c.phone || '',
    email: c.email || '',
    status: c.customer_type,
    enquiryCategory: c.enquiry_category || 'Online Store Enquiry',
    preferredLanguage: c.preferred_language,
    previousSummary: c.previous_summary || 'No previous sales call summary recorded.',
    businessName: c.business_name || '',
    businessType: c.business_type || '',
    city: c.city || '',
    sellingChannels: c.selling_channels || '',
    productCount: c.product_count || '',
    leadStatus: c.lead_status || 'Warm',
    businessRequirements: c.business_requirements || '',
    interestedPlan: c.interested_plan || '',
    recommendedPlan: c.recommended_plan || '',
    followUpStatus: c.follow_up_status || 'Pending',
    callbackRequested: Boolean(c.callback_requested),
    callbackPreferredTime: c.callback_preferred_time || '',
    callOutcome: c.call_outcome || '',
    additionalNotes: c.additional_notes || '',
    isLiveProfile: true,
  };
}

export function Customers({
  searchQuery = '',
  backendOnline,
  backendError = '',
  retryingConnection = false,
  onRetryConnection,
  onNotify,
}) {
  const [customers, setCustomers] = useState([]);
  const [loading, setLoading] = useState(false);
  const [localSearch, setLocalSearch] = useState('');
  const [statusFilter, setStatusFilter] = useState('All');
  const [leadFilter, setLeadFilter] = useState('All');
  const [currentPage, setCurrentPage] = useState(1);
  const [selectedCustomer, setSelectedCustomer] = useState(null);
  const [customerPendingDelete, setCustomerPendingDelete] = useState(null);
  const [showCreateModal, setShowCreateModal] = useState(false);
  const [formState, setFormState] = useState({
    name: '',
    phone: '',
    email: '',
    customer_type: 'New Customer',
    enquiry_category: 'Online Store Enquiry',
    preferred_language: 'English',
    business_type: '',
    lead_status: 'Warm',
    interested_plan: '',
    callback_requested: false,
    previous_summary: '',
  });

  const loadCustomers = useCallback(async () => {
    if (!backendOnline) {
      setCustomers([]);
      return;
    }
    setLoading(true);
    try {
      const res = await customersApi.list({ limit: 100 });
      setCustomers((res.data?.items || []).map(mapApiCustomer));
    } catch (err) {
      onNotify?.(`Could not load customers: ${err.message}`);
    } finally {
      setLoading(false);
    }
  }, [backendOnline, onNotify]);

  useEffect(() => {
    loadCustomers();
  }, [loadCustomers]);

  const combinedQuery = (localSearch || searchQuery).trim().toLowerCase();

  const filteredCustomers = useMemo(() => {
    return customers.filter((cust) => {
      const matchesStatus = statusFilter === 'All' || cust.status === statusFilter;
      const matchesLead =
        leadFilter === 'All' ||
        (leadFilter === 'Callbacks'
          ? cust.callbackRequested
          : cust.leadStatus === leadFilter);
      const matchesSearch =
        !combinedQuery ||
        String(cust.id).toLowerCase().includes(combinedQuery) ||
        cust.name.toLowerCase().includes(combinedQuery) ||
        cust.enquiryCategory.toLowerCase().includes(combinedQuery) ||
        (cust.businessType || '').toLowerCase().includes(combinedQuery) ||
        (cust.interestedPlan || cust.recommendedPlan || '').toLowerCase().includes(combinedQuery) ||
        cust.phone.toLowerCase().includes(combinedQuery);
      return matchesStatus && matchesLead && matchesSearch;
    });
  }, [customers, combinedQuery, statusFilter, leadFilter]);

  useEffect(() => {
    setCurrentPage(1);
  }, [combinedQuery, statusFilter, leadFilter]);

  const paginatedCustomers = useMemo(() => {
    const start = (currentPage - 1) * PAGE_SIZE;
    return filteredCustomers.slice(start, start + PAGE_SIZE);
  }, [filteredCustomers, currentPage]);

  const handleCreateCustomer = async (e) => {
    e.preventDefault();
    if (!formState.name.trim()) return;

    try {
      const payload = {
        ...formState,
        email: formState.email.trim() || null,
        phone: formState.phone.trim() || null,
        business_type: formState.business_type.trim() || null,
        interested_plan: formState.interested_plan || null,
        previous_summary: formState.previous_summary.trim() || null,
      };
      const res = await customersApi.create(payload);
      setCustomers((prev) => [mapApiCustomer(res.data), ...prev]);
      setShowCreateModal(false);
      setFormState({
        name: '',
        phone: '',
        email: '',
        customer_type: 'New Customer',
        enquiry_category: 'Online Store Enquiry',
        preferred_language: 'English',
        business_type: '',
        lead_status: 'Warm',
        interested_plan: '',
        callback_requested: false,
        previous_summary: '',
      });
      onNotify?.(`Lead "${res.data.name}" saved.`);
    } catch (err) {
      onNotify?.(
        err.response?.data?.error?.message || `Failed to create customer: ${err.message}`
      );
    }
  };

  const handleConfirmDeleteCustomer = async () => {
    if (!customerPendingDelete) return;
    const cust = customerPendingDelete;
    setCustomerPendingDelete(null);
    if (!backendOnline || !cust.dbId) return;
    try {
      await customersApi.remove(cust.dbId);
      setCustomers((prev) => prev.filter((item) => item.dbId !== cust.dbId));
      onNotify?.(`Deleted customer "${cust.name}".`);
    } catch (err) {
      onNotify?.(`Delete failed: ${err.message}`);
    }
  };

  if (!backendOnline) {
    return (
      <BackendOfflineNotice
        title="Customer directory unavailable"
        message={
          backendError ||
          'Start the backend server and PostgreSQL database to view and manage customer records.'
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
            <Info size={12} /> MyShopzzy Leads & CRM
          </span>
          <span>Track Hot, Warm, and Cold leads, business types, plan recommendations, and callback follow-ups.</span>
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={loadCustomers}
            disabled={loading}
          >
            <RefreshCw size={14} />
            Refresh
          </button>
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={() => setShowCreateModal(true)}
          >
            <UserPlus size={15} />
            Add Customer
          </button>
        </div>
      </div>

      <section className="card">
        <div className="card-header">
          <div className="card-title-group">
            <h2 className="card-title">
              <Users size={18} color="#2563eb" />
              Sales Leads & Customers ({filteredCustomers.length})
            </h2>
            <p className="card-subtitle">
              Hot / Warm / Cold classification, requirements, plan recommendations, and follow-ups
            </p>
          </div>
        </div>

        <div className="card-body" style={{ borderBottom: '1px solid var(--border-color)' }}>
          <div className="toolbar-row">
            <div className="toolbar-filters">
              <div className="search-box">
                <Search size={16} />
                <input
                  type="search"
                  className="input-control"
                  placeholder="Search name, Customer ID, category..."
                  value={localSearch}
                  onChange={(e) => setLocalSearch(e.target.value)}
                  aria-label="Search customers"
                />
              </div>

              <select
                className="select-control"
                style={{ width: 'auto', minWidth: 165 }}
                value={leadFilter}
                onChange={(e) => setLeadFilter(e.target.value)}
                aria-label="Filter by lead temperature"
              >
                <option value="All">All Leads (Hot/Warm/Cold)</option>
                <option value="Hot">Hot Leads</option>
                <option value="Warm">Warm Leads</option>
                <option value="Cold">Cold Leads</option>
                <option value="Callbacks">Callbacks Requested</option>
              </select>

              <select
                className="select-control"
                style={{ width: 'auto', minWidth: 180 }}
                value={statusFilter}
                onChange={(e) => setStatusFilter(e.target.value)}
                aria-label="Filter by customer status"
              >
                <option value="All">All Customer Types</option>
                <option value="Returning Customer">Returning Customer</option>
                <option value="New Customer">New Customer</option>
              </select>
            </div>
          </div>
        </div>

        <div className="table-responsive">
          <table className="data-table">
            <thead>
              <tr>
                <th>Lead / Contact</th>
                <th>Business & Channels</th>
                <th>Lead Status</th>
                <th>Plan Fit</th>
                <th>Follow-Up / Outcome</th>
                <th>Language</th>
                <th style={{ textAlign: 'right' }}>Actions</th>
              </tr>
            </thead>
            <tbody>
              {loading ? (
                Array.from({ length: 5 }).map((_, idx) => (
                  <tr key={idx}>
                    <td colSpan={7}>
                      <div className="skeleton-line" />
                    </td>
                  </tr>
                ))
              ) : filteredCustomers.length === 0 ? (
                <tr>
                  <td colSpan={7}>
                    <div className="empty-state">
                      <Users size={28} color="var(--primary)" />
                      <strong>No customer records found</strong>
                      <span>
                        {localSearch || statusFilter !== 'All'
                          ? 'No customers match your current search or filter.'
                          : 'Add your first customer profile to organize voice and chat history.'}
                      </span>
                      {localSearch || statusFilter !== 'All' ? (
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => {
                            setLocalSearch('');
                            setStatusFilter('All');
                          }}
                        >
                          Clear Filters
                        </button>
                      ) : (
                        backendOnline && (
                          <button
                            type="button"
                            className="btn btn-primary btn-sm"
                            onClick={() => setShowCreateModal(true)}
                          >
                            <UserPlus size={14} /> Add Customer
                          </button>
                        )
                      )}
                    </div>
                  </td>
                </tr>
              ) : (
                paginatedCustomers.map((cust) => {
                  const cleanPhone =
                    cust.phone && cust.phone !== 'Not provided' ? cust.phone : null;
                  return (
                    <tr key={cust.dbId || cust.id}>
                      <td>
                        <div style={{ fontWeight: 600 }}>{cust.name}</div>
                        <div className="tabular-nums" style={{ fontSize: '0.76rem', color: 'var(--muted)' }}>
                          {cleanPhone || String(cust.id).slice(0, 12)}
                        </div>
                      </td>
                      <td>
                        <div style={{ fontWeight: 500 }}>{cust.businessType || cust.enquiryCategory}</div>
                        {cust.sellingChannels && (
                          <div style={{ fontSize: '0.75rem', color: 'var(--muted)' }}>{cust.sellingChannels}</div>
                        )}
                      </td>
                      <td>
                        <span
                          className={`badge ${
                            cust.leadStatus === 'Hot'
                              ? 'badge-rose'
                              : cust.leadStatus === 'Cold'
                              ? 'badge-blue'
                              : 'badge-amber'
                          }`}
                        >
                          {cust.leadStatus || 'Warm'}
                        </span>
                      </td>
                      <td>
                        {cust.interestedPlan || cust.recommendedPlan ? (
                          <span className="badge badge-emerald">
                            {cust.interestedPlan || cust.recommendedPlan}
                          </span>
                        ) : (
                          <span style={{ color: 'var(--muted)' }}>—</span>
                        )}
                      </td>
                      <td>
                        <div style={{ fontSize: '0.82rem' }}>{cust.callOutcome || cust.followUpStatus}</div>
                        {cust.callbackRequested && (
                          <span className="badge badge-amber" style={{ marginTop: 2 }}>
                            Callback{cust.callbackPreferredTime ? `: ${cust.callbackPreferredTime}` : ''}
                          </span>
                        )}
                      </td>
                      <td>
                        <span className="badge badge-slate">{cust.preferredLanguage}</span>
                      </td>
                      <td style={{ textAlign: 'right', whiteSpace: 'nowrap' }}>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          style={{ marginRight: backendOnline ? 6 : 0 }}
                          onClick={() => setSelectedCustomer(cust)}
                        >
                          <Eye size={14} />
                          Inspect
                        </button>
                        {backendOnline && (
                          <button
                            type="button"
                            className="btn btn-danger btn-sm"
                            onClick={() => setCustomerPendingDelete(cust)}
                            title={`Delete ${cust.name}`}
                            aria-label={`Delete ${cust.name}`}
                          >
                            <Trash2 size={14} />
                          </button>
                        )}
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
          totalItems={filteredCustomers.length}
          pageSize={PAGE_SIZE}
          onPageChange={setCurrentPage}
          itemLabel="customers"
        />
      </section>

      {customerPendingDelete && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Confirm Customer Deletion"
          onClick={() => setCustomerPendingDelete(null)}
        >
          <div className="modal-card modal-sm" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3 style={{ margin: 0, fontSize: '1rem', display: 'flex', alignItems: 'center', gap: 8 }}>
                <AlertTriangle size={18} color="#e11d48" />
                Delete Customer?
              </h3>
              <button
                type="button"
                className="icon-btn"
                onClick={() => setCustomerPendingDelete(null)}
              >
                <X size={18} />
              </button>
            </div>
            <div className="modal-body" style={{ fontSize: '0.88rem', color: 'var(--text-secondary)' }}>
              Removing <strong>{customerPendingDelete.name}</strong> will permanently delete their
              customer record and linked conversation history.
            </div>
            <div className="modal-footer">
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => setCustomerPendingDelete(null)}
              >
                Cancel
              </button>
              <button
                type="button"
                className="btn btn-danger"
                onClick={handleConfirmDeleteCustomer}
              >
                Delete Customer
              </button>
            </div>
          </div>
        </div>
      )}

      {selectedCustomer && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Customer Profile Modal"
          onClick={() => setSelectedCustomer(null)}
        >
          <div className="modal-card modal-sm" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3 style={{ margin: 0, fontSize: '1rem' }}>Customer Profile</h3>
              <button
                type="button"
                className="icon-btn"
                onClick={() => setSelectedCustomer(null)}
                aria-label="Close customer profile"
              >
                <X size={18} />
              </button>
            </div>
            <div style={{ padding: 16 }}>
              <CustomerPanel customer={selectedCustomer} />
            </div>
          </div>
        </div>
      )}

      {showCreateModal && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Add Customer Modal"
          onClick={() => setShowCreateModal(false)}
        >
          <form
            className="modal-card modal-sm"
            onClick={(e) => e.stopPropagation()}
            onSubmit={handleCreateCustomer}
          >
            <div className="modal-header">
              <h3 style={{ margin: 0, fontSize: '1rem' }}>Add Customer</h3>
              <button
                type="button"
                className="icon-btn"
                onClick={() => setShowCreateModal(false)}
              >
                <X size={18} />
              </button>
            </div>
            <div className="modal-body form-grid">
              <div className="form-field">
                <label className="form-label">Full Name *</label>
                <input
                  required
                  className="input-control"
                  value={formState.name}
                  onChange={(e) => setFormState((p) => ({ ...p, name: e.target.value }))}
                  placeholder="e.g. Ananya Rao"
                />
              </div>
              <div className="form-field">
                <label className="form-label">Phone</label>
                <input
                  className="input-control"
                  value={formState.phone}
                  onChange={(e) => setFormState((p) => ({ ...p, phone: e.target.value }))}
                  placeholder="+91 98400 00000"
                />
              </div>
              <div className="form-field">
                <label className="form-label">Email</label>
                <input
                  type="email"
                  className="input-control"
                  value={formState.email}
                  onChange={(e) => setFormState((p) => ({ ...p, email: e.target.value }))}
                  placeholder="customer@example.com"
                />
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                <div className="form-field">
                  <label className="form-label">Customer Type</label>
                  <select
                    className="select-control"
                    value={formState.customer_type}
                    onChange={(e) =>
                      setFormState((p) => ({ ...p, customer_type: e.target.value }))
                    }
                  >
                    <option value="New Customer">New Customer</option>
                    <option value="Returning Customer">Returning Customer</option>
                  </select>
                </div>
                <div className="form-field">
                  <label className="form-label">Language</label>
                  <select
                    className="select-control"
                    value={formState.preferred_language}
                    onChange={(e) =>
                      setFormState((p) => ({ ...p, preferred_language: e.target.value }))
                    }
                  >
                    <option value="English">English</option>
                    <option value="Telugu">Telugu</option>
                    <option value="Hindi">Hindi</option>
                  </select>
                </div>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                <div className="form-field">
                  <label className="form-label">Business Type</label>
                  <input
                    className="input-control"
                    value={formState.business_type}
                    onChange={(e) => setFormState((p) => ({ ...p, business_type: e.target.value }))}
                    placeholder="e.g. 1 Gram Jewellery, Clothing"
                  />
                </div>
                <div className="form-field">
                  <label className="form-label">Lead Temperature</label>
                  <select
                    className="select-control"
                    value={formState.lead_status}
                    onChange={(e) => setFormState((p) => ({ ...p, lead_status: e.target.value }))}
                  >
                    <option value="Hot">Hot</option>
                    <option value="Warm">Warm</option>
                    <option value="Cold">Cold</option>
                  </select>
                </div>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                <div className="form-field">
                  <label className="form-label">Interested Plan</label>
                  <select
                    className="select-control"
                    value={formState.interested_plan}
                    onChange={(e) => setFormState((p) => ({ ...p, interested_plan: e.target.value }))}
                  >
                    <option value="">Not decided</option>
                    <option value="Pro">Pro (₹1,999/yr)</option>
                    <option value="Advance">Advance (₹2,999/yr)</option>
                    <option value="International">International (₹9,599/yr)</option>
                  </select>
                </div>
                <div className="form-field">
                  <label className="form-label">Enquiry Category</label>
                  <select
                    className="select-control"
                    value={formState.enquiry_category}
                    onChange={(e) =>
                      setFormState((p) => ({ ...p, enquiry_category: e.target.value }))
                    }
                  >
                    <option value="Online Store Enquiry">Online Store Enquiry</option>
                    <option value="Pricing & Plans">Pricing & Plans</option>
                    <option value="POS & Offline Billing">POS & Offline Billing</option>
                    <option value="Shipping & Integrations">Shipping & Integrations</option>
                    <option value="Demo / Callback Request">Demo / Callback Request</option>
                    <option value="General Enquiry">General Enquiry</option>
                  </select>
                </div>
              </div>
            </div>
            <div className="modal-footer">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setShowCreateModal(false)}
              >
                Cancel
              </button>
              <button type="submit" className="btn btn-primary btn-sm">
                Save Customer
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}

export default Customers;
