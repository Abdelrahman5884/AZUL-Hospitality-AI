from fastapi import APIRouter, HTTPException

from app.core.dependencies import booking_repository
from app.schemas.booking import (
    BookingRequest,
    BookingStatusUpdate,
)
from app.services.booking_status import BookingStatusService
from app.services.audit_log import AuditLogger


router = APIRouter(
    prefix="/bookings",
    tags=["Bookings"],
)


@router.post(
    "",
    response_model=BookingRequest,
)
def create_booking(
    request: BookingRequest,
) -> BookingRequest:

    try:
        return booking_repository.create(request)

    except ValueError as exc:
        status_code = 409 if "already exists" in str(exc) else 400
        raise HTTPException(
            status_code=status_code,
            detail=str(exc),
        )


@router.post(
    "/{booking_id}/status",
)
def update_booking_status(
    booking_id: int,
    request: BookingStatusUpdate,
    staff_id: int | None = None,
):

    try:
        booking = booking_repository.update_status(
            booking_id=booking_id,
            status=request.status,
            staff_note=request.staff_note,
        )

        action = (
            "booking_confirmation"
            if request.status.value == "accepted"
            else "booking_rejection"
            if request.status.value == "rejected"
            else "booking_status_update"
        )
        AuditLogger.log(
            action,
            staff_id=staff_id,
            conversation_id=booking.conversation_id,
            hotel_id=booking.hotel_id,
            booking_id=booking.booking_id,
        )

        guest_message = BookingStatusService.get_guest_message(
            booking
        )

        return {
            "booking": booking,
            "conversation_id": booking.conversation_id,
            "guest_message": guest_message,
        }

    except ValueError as exc:
        message = str(exc)
        status_code = 404 if "not found" in message else 400
        raise HTTPException(
            status_code=status_code,
            detail=message,
        )
