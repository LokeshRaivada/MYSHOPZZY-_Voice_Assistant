"""Customer CRUD endpoints backed by PostgreSQL + SQLAlchemy."""

from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from app.api.deps import require_admin
from app.core.database import get_db
from app.schemas.customers import (
    CustomerCreate,
    CustomerOut,
    CustomersResponse,
    CustomerUpdate,
)
from app.services.customer_service import CustomerService

router = APIRouter(
    prefix="/customers",
    tags=["Customers"],
    dependencies=[Depends(require_admin)],
)


@router.post(
    "",
    response_model=CustomerOut,
    status_code=status.HTTP_201_CREATED,
    summary="Create Customer",
)
async def create_customer(
    payload: CustomerCreate,
    db: Session = Depends(get_db),
) -> CustomerOut:
    customer = CustomerService(db).create_customer(payload)
    return CustomerOut.model_validate(customer)


@router.get(
    "",
    response_model=CustomersResponse,
    summary="List Customers",
)
async def list_customers(
    limit: int = Query(default=20, ge=1, le=100, description="Maximum items to return."),
    offset: int = Query(default=0, ge=0, description="Pagination offset."),
    search: Optional[str] = Query(default=None, description="Search by name, email, phone, business, plan, or category."),
    customer_type: Optional[str] = Query(default=None, description="Filter by New/Returning Customer."),
    lead_status: Optional[str] = Query(default=None, description="Filter by Hot, Warm, or Cold lead status."),
    follow_up_status: Optional[str] = Query(default=None, description="Filter by follow-up status."),
    callback_requested: Optional[bool] = Query(default=None, description="Filter leads requiring callback."),
    db: Session = Depends(get_db),
) -> CustomersResponse:
    items, total = CustomerService(db).list_customers(
        limit=limit,
        offset=offset,
        search=search,
        customer_type=customer_type,
        lead_status=lead_status,
        follow_up_status=follow_up_status,
        callback_requested=callback_requested,
    )
    return CustomersResponse(
        status="ok",
        implemented=True,
        items=[CustomerOut.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{customer_id}",
    response_model=CustomerOut,
    summary="Get Customer by ID",
)
async def get_customer(
    customer_id: UUID,
    db: Session = Depends(get_db),
) -> CustomerOut:
    customer = CustomerService(db).get_customer(customer_id)
    return CustomerOut.model_validate(customer)


@router.patch(
    "/{customer_id}",
    response_model=CustomerOut,
    summary="Update Customer",
)
async def update_customer(
    customer_id: UUID,
    payload: CustomerUpdate,
    db: Session = Depends(get_db),
) -> CustomerOut:
    customer = CustomerService(db).update_customer(customer_id, payload)
    return CustomerOut.model_validate(customer)


@router.delete(
    "/{customer_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete Customer",
)
async def delete_customer(
    customer_id: UUID,
    db: Session = Depends(get_db),
) -> Response:
    CustomerService(db).delete_customer(customer_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
