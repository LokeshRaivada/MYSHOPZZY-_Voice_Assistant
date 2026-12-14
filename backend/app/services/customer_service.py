"""Customer business service."""

from typing import List, Optional, Tuple
from uuid import UUID

from fastapi import status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.exceptions import AppException
from app.models.customer import Customer
from app.repositories.customer_repository import CustomerRepository
from app.schemas.customers import CustomerCreate, CustomerUpdate


class CustomerService:
    """Orchestrates customer validation and database persistence."""

    def __init__(self, db: Session) -> None:
        self.repo = CustomerRepository(db)

    def create_customer(self, payload: CustomerCreate) -> Customer:
        if payload.email and self.repo.get_by_email(payload.email):
            raise AppException(
                message="A customer with this email already exists.",
                status_code=status.HTTP_409_CONFLICT,
                code="DUPLICATE_EMAIL",
            )
        if payload.external_id and self.repo.get_by_external_id(payload.external_id):
            raise AppException(
                message="A customer with this external_id already exists.",
                status_code=status.HTTP_409_CONFLICT,
                code="DUPLICATE_EXTERNAL_ID",
            )

        customer = Customer(**payload.model_dump())
        try:
            return self.repo.create(customer)
        except IntegrityError as exc:
            self.repo.db.rollback()
            raise AppException(
                message="Customer record violates a uniqueness constraint.",
                status_code=status.HTTP_409_CONFLICT,
                code="CUSTOMER_CONFLICT",
            ) from exc

    def list_customers(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        search: Optional[str] = None,
        customer_type: Optional[str] = None,
        lead_status: Optional[str] = None,
        follow_up_status: Optional[str] = None,
        callback_requested: Optional[bool] = None,
    ) -> Tuple[List[Customer], int]:
        return self.repo.list(
            limit=limit,
            offset=offset,
            search=search,
            customer_type=customer_type,
            lead_status=lead_status,
            follow_up_status=follow_up_status,
            callback_requested=callback_requested,
        )

    def get_customer(self, customer_id: UUID) -> Customer:
        customer = self.repo.get_by_id(customer_id)
        if customer is None:
            raise AppException(
                message="Customer not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                code="CUSTOMER_NOT_FOUND",
            )
        return customer

    def update_customer(self, customer_id: UUID, payload: CustomerUpdate) -> Customer:
        customer = self.get_customer(customer_id)
        updates = payload.model_dump(exclude_unset=True)
        if not updates:
            return customer

        try:
            return self.repo.update(customer, updates)
        except IntegrityError as exc:
            self.repo.db.rollback()
            raise AppException(
                message="Customer update conflicts with an existing record.",
                status_code=status.HTTP_409_CONFLICT,
                code="CUSTOMER_CONFLICT",
            ) from exc

    def delete_customer(self, customer_id: UUID) -> None:
        customer = self.get_customer(customer_id)
        self.repo.delete(customer)
