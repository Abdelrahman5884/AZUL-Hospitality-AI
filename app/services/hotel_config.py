from app.schemas.booking import BookingConfig, BookingField


class HotelConfigService:
    def __init__(self):
        self._configs = {
            "qusour_el_arab": BookingConfig(
                hotel_id="qusour_el_arab",
                fields=[
                    BookingField(
                        name="accommodation_type",
                        description="Accommodation type, such as Single room, Double room, or Tent",
                    ),
                    BookingField(
                        name="number_of_rooms",
                        description="Number of rooms or tents needed",
                    ),
                    BookingField(
                        name="guests",
                        description="Number of guests",
                    ),
                    BookingField(
                        name="check_in",
                        description="Check-in date",
                    ),
                    BookingField(
                        name="check_out",
                        description="Check-out date",
                    ),
                    BookingField(
                        name="payment",
                        description="Payment method, such as InstaPay or Bank Transfer",
                    ),
                    BookingField(
                        name="id_card",
                        description="National ID card number",
                    ),
                ],
            ),


        }

    def get_booking_config(
        self,
        hotel_id: str,
    ) -> BookingConfig:
        config = self._configs.get(hotel_id)

        if config is None:
            raise ValueError(
                f"No booking configuration found for hotel: {hotel_id}"
            )

        return config

