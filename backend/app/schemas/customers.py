"""Customer Pydantic schemas for PostgreSQL CRUD operations."""

from datetime import datetime
from typing import List, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class CustomerCreate(BaseModel):
    """Payload for creating a customer record."""

    external_id: Optional[str] = Field(default=None, max_length=64)
    name: str = Field(..., min_length=1, max_length=160)
    phone: Optional[str] = Field(default=None, max_length=40)
    email: Optional[str] = Field(default=None, max_length=255)
    customer_type: str = Field(default="New Customer", max_length=40)
    enquiry_category: Optional[str] = Field(default=None, max_length=120)
    preferred_language: str = Field(default="English", max_length=40)
    previous_summary: Optional[str] = None
    business_name: Optional[str] = Field(default=None, max_length=160)
    business_type: Optional[str] = Field(default=None, max_length=120)
    city: Optional[str] = Field(default=None, max_length=100)
    selling_channels: Optional[str] = Field(default=None, max_length=200)
    product_count: Optional[str] = Field(default=None, max_length=60)
    lead_status: str = Field(default="Warm", max_length=20)
    business_requirements: Optional[str] = None
    interested_plan: Optional[str] = Field(default=None, max_length=60)
    recommended_plan: Optional[str] = Field(default=None, max_length=60)
    follow_up_status: str = Field(default="Pending", max_length=40)
    callback_requested: bool = False
    callback_preferred_time: Optional[str] = Field(default=None, max_length=120)
    call_outcome: Optional[str] = Field(default=None, max_length=80)
    additional_notes: Optional[str] = None


class CustomerUpdate(BaseModel):
    """Payload for updating a customer record."""

    external_id: Optional[str] = Field(default=None, max_length=64)
    name: Optional[str] = Field(default=None, min_length=1, max_length=160)
    phone: Optional[str] = Field(default=None, max_length=40)
    email: Optional[str] = Field(default=None, max_length=255)
    customer_type: Optional[str] = Field(default=None, max_length=40)
    enquiry_category: Optional[str] = Field(default=None, max_length=120)
    preferred_language: Optional[str] = Field(default=None, max_length=40)
    previous_summary: Optional[str] = None
    business_name: Optional[str] = Field(default=None, max_length=160)
    business_type: Optional[str] = Field(default=None, max_length=120)
    city: Optional[str] = Field(default=None, max_length=100)
    selling_channels: Optional[str] = Field(default=None, max_length=200)
    product_count: Optional[str] = Field(default=None, max_length=60)
    lead_status: Optional[str] = Field(default=None, max_length=20)
    business_requirements: Optional[str] = None
    interested_plan: Optional[str] = Field(default=None, max_length=60)
    recommended_plan: Optional[str] = Field(default=None, max_length=60)
    follow_up_status: Optional[str] = Field(default=None, max_length=40)
    callback_requested: Optional[bool] = None
    callback_preferred_time: Optional[str] = Field(default=None, max_length=120)
    call_outcome: Optional[str] = Field(default=None, max_length=80)
    additional_notes: Optional[str] = None


class CustomerOut(BaseModel):
    """Serialized customer record returned by REST endpoints."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    external_id: Optional[str] = None
    name: str
    phone: Optional[str] = None
    email: Optional[str] = None
    customer_type: str
    enquiry_category: Optional[str] = None
    preferred_language: str
    previous_summary: Optional[str] = None
    business_name: Optional[str] = None
    business_type: Optional[str] = None
    city: Optional[str] = None
    selling_channels: Optional[str] = None
    product_count: Optional[str] = None
    lead_status: str = "Warm"
    business_requirements: Optional[str] = None
    interested_plan: Optional[str] = None
    recommended_plan: Optional[str] = None
    follow_up_status: str = "Pending"
    callback_requested: bool = False
    callback_preferred_time: Optional[str] = None
    call_outcome: Optional[str] = None
    additional_notes: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class CustomersResponse(BaseModel):
    """Paginated response model for GET /api/v1/customers."""

    status: str = "ok"
    implemented: bool = True
    items: List[CustomerOut] = Field(default_factory=list)
    total: int = 0
    limit: int = 20
    offset: int = 0
