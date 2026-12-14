"""Customer SQLAlchemy repository."""

from typing import List, Optional, Tuple
from uuid import UUID

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.models.customer import Customer
from app.repositories.base import BaseRepository


class CustomerRepository(BaseRepository):
    """Database CRUD operations for Customer entities."""

    def __init__(self, db: Session) -> None:
        super().__init__(db)

    def create(self, customer: Customer) -> Customer:
        self.db.add(customer)
        self.db.commit()
        self.db.refresh(customer)
        return customer

    def get_by_id(self, customer_id: UUID) -> Optional[Customer]:
        stmt = select(Customer).where(Customer.id == customer_id)
        return self.db.execute(stmt).scalar_one_or_none()

    def get_by_email(self, email: str) -> Optional[Customer]:
        stmt = select(Customer).where(Customer.email == email)
        return self.db.execute(stmt).scalar_one_or_none()

    def get_by_external_id(self, external_id: str) -> Optional[Customer]:
        stmt = select(Customer).where(Customer.external_id == external_id)
        return self.db.execute(stmt).scalar_one_or_none()

    def list(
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
        filters = []
        if customer_type:
            filters.append(Customer.customer_type == customer_type)
        if lead_status:
            filters.append(Customer.lead_status == lead_status)
        if follow_up_status:
            filters.append(Customer.follow_up_status == follow_up_status)
        if callback_requested is not None:
            filters.append(Customer.callback_requested == callback_requested)
        if search:
            pattern = f"%{search.strip()}%"
            filters.append(
                or_(
                    Customer.name.ilike(pattern),
                    Customer.email.ilike(pattern),
                    Customer.phone.ilike(pattern),
                    Customer.external_id.ilike(pattern),
                    Customer.enquiry_category.ilike(pattern),
                    Customer.business_name.ilike(pattern),
                    Customer.business_type.ilike(pattern),
                    Customer.city.ilike(pattern),
                    Customer.interested_plan.ilike(pattern),
                    Customer.recommended_plan.ilike(pattern),
                )
            )

        count_stmt = select(func.count(Customer.id)).where(*filters)
        total = self.db.execute(count_stmt).scalar_one()

        items_stmt = (
            select(Customer)
            .where(*filters)
            .order_by(Customer.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        items = list(self.db.execute(items_stmt).scalars().all())
        return items, total

    def update(self, customer: Customer, updates: dict) -> Customer:
        for field, value in updates.items():
            setattr(customer, field, value)
        self.db.add(customer)
        self.db.commit()
        self.db.refresh(customer)
        return customer

    def delete(self, customer: Customer) -> None:
        self.db.delete(customer)
        self.db.commit()
