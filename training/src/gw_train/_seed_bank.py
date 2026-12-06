"""Deterministic bilingual (Vietnamese & English) synthetic seed generator.

Covers 7 business domains (``logistics``, ``ecommerce``, ``fintech``, ``it_sre``,
``booking``, ``hr``, ``customer_support``) with balanced task ratios
(``~55% json_extract``, ``~30% tool_call``, ``~15% should_abstain=True``) and high
lexical diversity so generated prompts stay disjoint from ``eval/held_out.jsonl``
and pass internal deduplication in ``filter_training_leakage``.
"""

from __future__ import annotations

from typing import Any

DOMAINS: tuple[str, ...] = (
    "logistics",
    "ecommerce",
    "fintech",
    "it_sre",
    "booking",
    "hr",
    "customer_support",
)
LANGUAGES: tuple[str, ...] = ("vi", "en")

_SYS_VI_JSON = (
    "Trích xuất thông tin có cấu trúc từ văn bản tiếng Việt đúng theo JSON Schema. "
    "Nếu văn bản nguồn thiếu dữ liệu bắt buộc, đặt abstain=true và liệt kê vào missing_fields, tuyệt đối không bịa."
)
_SYS_EN_JSON = (
    "Extract structured data strictly matching the provided JSON Schema. "
    "If required information is missing from the source text, set abstain=true and list missing_fields instead of guessing."
)
_SYS_VI_TOOL = (
    "Chọn đúng công cụ (function tool) và điền tham số chính xác từ yêu cầu của người dùng. "
    "Nếu thiếu tham số bắt buộc hoặc không có công cụ phù hợp, không gọi tool và từ chối rõ ràng."
)
_SYS_EN_TOOL = (
    "Select the appropriate function tool and populate its arguments from the user request. "
    "If required parameters are missing or no tool applies, abstain without calling any tool."
)

# Disjoint multi-word pools indexed with coprime strides to prevent template collisions.
_VI_PEOPLE = (
    "Nguyễn Minh Tuấn", "Trần Thị Lan Anh", "Lê Văn Khải", "Phạm Hồng Nhung",
    "Hoàng Quốc Việt", "Đặng Thu Thảo", "Bùi Xuân Trường", "Đỗ Bảo Ngọc",
    "Võ Thành Đạt", "Ngô Phương Uyên", "Dương Gia Huy", "Phan Thanh Trúc",
    "Lý Ngọc Diệp", "Trương Quang Minh", "Đinh Hải Yến", "Huỳnh Tấn Phát",
    "Tạ Kim Oanh", "Mai Đức Trọng", "Kiều Mỹ Linh", "Tô Hoàng Nam",
    "Lâm Thùy Dung", "Châu Văn Bình", "Vương Ngọc Ánh", "Cao Tiến Dũng",
)
_EN_PEOPLE = (
    "Claire Donovan", "Derek Patel", "Nadia Kowalski", "Owen Gallagher",
    "Rachel Takahashi", "Samuel Brooks", "Tessa Lindqvist", "Victor Morales",
    "Hannah Bergman", "Isaac Alverez", "Julia Chen", "Kenneth Okafor",
    "Lauren Whitaker", "Malcolm Reid", "Nora Lindholm", "Oscar Fernandez",
    "Paula Novak", "Quentin Mercer", "Rebecca Hoffman", "Simon Alvarez",
    "Teresa Russo", "Umar Farooq", "Valerie Cho", "Wesley Bennett",
)
_VI_CITIES = (
    "Quận 7, TP. Hồ Chí Minh", "Ba Đình, Hà Nội", "Sơn Trà, Đà Nẵng",
    "Ninh Kiều, Cần Thơ", "Lê Chân, Hải Phòng", "Biên Hòa, Đồng Nai",
    "Thủ Dầu Một, Bình Dương", "Vĩnh Yên, Vĩnh Phúc", "Pleiku, Gia Lai",
    "Buôn Ma Thuột, Đắk Lắk", "Phan Thiết, Bình Thuận", "Long Xuyên, An Giang",
    "Mỹ Tho, Tiền Giang", "Vinh, Nghệ An", "Hạ Long, Quảng Ninh",
    "Tam Kỳ, Quảng Nam", "Tuy Hòa, Phú Yên",
)
_EN_CITIES = (
    "Austin, TX", "Portland, OR", "Raleigh, NC", "Columbus, OH",
    "Minneapolis, MN", "Salt Lake City, UT", "Nashville, TN", "Tampa, FL",
    "Pittsburgh, PA", "San Diego, CA", "Charlotte, NC", "Madison, WI",
    "Kansas City, MO", "Richmond, VA", "Boise, ID", "Burlington, VT",
    "Omaha, NE",
)
_VI_COMPANIES = (
    "Công ty Vận tải Đông Phương", "Hợp tác xã Nông sản Xanh", "Tập đoàn Bán lẻ Sao Việt",
    "Công ty Phần mềm Bạch Kim", "Xưởng Cơ khí Tân Tiến", "Nhà thuốc An Khang Thịnh",
    "Trung tâm Giáo dục Trí Việt", "Công ty Thực phẩm Sạch Mekong",
    "Chuỗi Cà phê Cao Nguyên", "Công ty Thiết bị Y tế Nam Á",
    "Doanh nghiệp Dệt may Hòa Bình", "Công ty Điện tử Á Châu",
    "Hệ thống Siêu thị Gia Đình", "Công ty Xây dựng Trường Sơn",
)
_EN_COMPANIES = (
    "Harborline Freight Corp", "Silveroak Retail Group", "Clearwater Health Systems",
    "Redwood Cloud Services", "Granite Peak Manufacturing", "Bluebird Logistics LLC",
    "Summit Ridge Financial", "Cascadia Energy Partners", "Beacon Point Analytics",
    "Ironwood Robotics Inc", "Northstar Hospitality", "Cedar Valley Foods",
    "Keystone Legal Ops", "Horizon Telecom Labs",
)


def _pick(pool: tuple[Any, ...], idx: int, stride: int = 1, offset: int = 0) -> Any:
    return pool[(idx * stride + offset) % len(pool)]


def _schema_obj(
    properties: dict[str, Any],
    required: list[str] | None = None,
) -> dict[str, Any]:
    req = required if required is not None else list(properties.keys())
    return {
        "type": "object",
        "properties": properties,
        "required": req,
        "additionalProperties": False,
    }


def _tool_def(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str] | None = None,
) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": _schema_obj(properties, required),
            },
        }
    ]


def _make_json_seed(
    seed_id: str,
    domain: str,
    lang: str,
    user_text: str,
    schema: dict[str, Any],
    expected_json: dict[str, Any],
    *,
    should_abstain: bool = False,
) -> dict[str, Any]:
    return {
        "id": seed_id,
        "domain": domain,
        "language": lang,
        "task_type": "json_extract",
        "messages": [
            {"role": "system", "content": _SYS_VI_JSON if lang == "vi" else _SYS_EN_JSON},
            {"role": "user", "content": user_text},
        ],
        "json_schema": schema,
        "tools": None,
        "expected_json": expected_json,
        "expected_tool_call": None,
        "should_abstain": should_abstain,
    }


def _make_tool_seed(
    seed_id: str,
    domain: str,
    lang: str,
    user_text: str,
    tools: list[dict[str, Any]],
    expected_tool_call: dict[str, Any] | None,
    *,
    should_abstain: bool = False,
) -> dict[str, Any]:
    return {
        "id": seed_id,
        "domain": domain,
        "language": lang,
        "task_type": "tool_call",
        "messages": [
            {"role": "system", "content": _SYS_VI_TOOL if lang == "vi" else _SYS_EN_TOOL},
            {"role": "user", "content": user_text},
        ],
        "json_schema": None,
        "tools": tools,
        "expected_json": None,
        "expected_tool_call": expected_tool_call,
        "should_abstain": should_abstain,
    }


# ---------------------------------------------------------------------------
# Per-domain JSON extraction builders (3 schemas x 3 varied phrasings each)
# ---------------------------------------------------------------------------

def _build_json_extract(domain: str, lang: str, idx: int, seed_id: str) -> dict[str, Any]:
    variant = idx % 3
    phrasing = (idx // 3) % 3
    day = 1 + (idx * 3) % 28
    month = 1 + (idx * 5) % 12
    date_iso = f"2027-{month:02d}-{day:02d}"
    date_vn = f"{day:02d}/{month:02d}/2027"

    if domain == "logistics" and lang == "vi":
        person = _pick(_VI_PEOPLE, idx, 5, 1)
        city = _pick(_VI_CITIES, idx, 7, 2)
        company = _pick(_VI_COMPANIES, idx, 3, 0)
        cargos = ("linh kiện bán dẫn", "cà phê hạt rang", "thiết bị đóng gói", "vật tư phòng sạch", "phụ tùng xe tải", "dược phẩm bảo quản lạnh")
        cargo = _pick(cargos, idx, 5, 3)
        if variant == 0:
            waybill = f"VD-{3100 + idx * 17}"
            weight = 12 + (idx * 7) % 180
            cod = (5 + idx % 20) * 150000
            ins = idx % 2 == 0
            text = (
                f"Vận đơn {waybill} của {company}: giao kiện hàng {cargo} nặng {weight} kg "
                f"tới người nhận {person} ở {city}, thu hộ COD {cod} VND, "
                f"{'có mua bảo hiểm hàng hóa' if ins else 'không đăng ký bảo hiểm'}."
                if phrasing == 0 else
                f"Phiếu gửi {waybill}: đơn vị {company} chuyển {weight} kg {cargo} đến {person} ({city}). "
                f"Tiền thu hộ {cod} VND; trạng thái bảo hiểm: {'đã mua' if ins else 'chưa mua'}."
                if phrasing == 1 else
                f"Chuyển phát {cargo} mã {waybill} do {company} phụ trách gửi cho {person} tại {city}, "
                f"khối lượng thực {weight} kg, thu hộ {cod} VND ({'kèm bảo hiểm' if ins else 'không bảo hiểm'})."
            )
            schema = _schema_obj({
                "waybill_id": {"type": "string"},
                "sender": {"type": "string"},
                "recipient": {"type": "string"},
                "destination": {"type": "string"},
                "cargo": {"type": "string"},
                "weight_kg": {"type": "integer"},
                "cod_vnd": {"type": "integer"},
                "insured": {"type": "boolean"},
            })
            exp = {
                "waybill_id": waybill, "sender": company, "recipient": person,
                "destination": city, "cargo": cargo, "weight_kg": weight,
                "cod_vnd": cod, "insured": ins,
            }
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        if variant == 1:
            manifest = f"BK-{520 + idx * 11}"
            pallets = 2 + idx % 14
            dock = 1 + (idx * 3) % 8
            temp_c = round(-18.0 + (idx % 6) * 2.5, 1)
            text = (
                f"Bảng kê xuất kho {manifest} ngày {date_vn}: xếp {pallets} pallet {cargo} tại cửa xuất số {dock} "
                f"của {company}, nhiệt độ kho lạnh duy trì {temp_c} độ C."
                if phrasing == 0 else
                f"Lệnh điều xe {manifest} ({date_vn}): {company} xuất {pallets} pallet hàng {cargo} qua cổng {dock}, "
                f"yêu cầu bảo quản ở mức {temp_c} độ C."
                if phrasing == 1 else
                f"Nhật ký bốc xếp {manifest} lập ngày {date_vn} cho {pallets} pallet {cargo} thuộc {company}, "
                f"vị trí cửa {dock}, cảm biến đo được {temp_c} độ C."
            )
            schema = _schema_obj({
                "manifest_id": {"type": "string"},
                "date": {"type": "string"},
                "company": {"type": "string"},
                "pallet_count": {"type": "integer"},
                "dock_number": {"type": "integer"},
                "temperature_c": {"type": "number"},
            })
            exp = {
                "manifest_id": manifest, "date": date_iso, "company": company,
                "pallet_count": pallets, "dock_number": dock, "temperature_c": temp_c,
            }
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        claim = f"KN-{700 + idx * 13}"
        modes = ("sea", "air", "road")
        mode_vi = {"sea": "đường biển", "air": "đường hàng không", "road": "đường bộ"}
        mode = modes[idx % 3]
        loss = (2 + idx % 9) * 450000
        text = (
            f"Hồ sơ bồi thường {claim}: lô {cargo} vận chuyển {mode_vi[mode]} tới {city} do {person} đứng tên "
            f"bị hư hỏng bao bì, giá trị thiệt hại ước tính {loss} VND."
            if phrasing == 0 else
            f"Báo cáo sự cố vận chuyển {claim} từ {person} tại {city}: hàng {cargo} đi {mode_vi[mode]} "
            f"gặp sự cố ẩm ướt, mức đề nghị đền bù {loss} VND."
            if phrasing == 1 else
            f"Phiếu khiếu nại {claim} của {person} ({city}) về lô {cargo} gửi {mode_vi[mode]}, "
            f"tổng thiệt hại ghi nhận {loss} VND."
        )
        schema = _schema_obj({
            "claim_id": {"type": "string"},
            "claimant": {"type": "string"},
            "city": {"type": "string"},
            "transport_mode": {"type": "string", "enum": ["sea", "air", "road"]},
            "damage_vnd": {"type": "integer"},
        })
        exp = {"claim_id": claim, "claimant": person, "city": city, "transport_mode": mode, "damage_vnd": loss}
        return _make_json_seed(seed_id, domain, lang, text, schema, exp)

    if domain == "logistics" and lang == "en":
        person = _pick(_EN_PEOPLE, idx, 5, 2)
        city = _pick(_EN_CITIES, idx, 7, 1)
        company = _pick(_EN_COMPANIES, idx, 3, 2)
        freights = ("lithium battery cells", "precision valves", "medical centrifuges", "roasted cocoa beans", "optical fiber spools", "refrigerated vaccines")
        freight = _pick(freights, idx, 5, 1)
        if variant == 0:
            bol = f"BOL-{4400 + idx * 19}"
            kg = 18.5 + (idx % 12) * 4.5
            tiers = ("standard", "expedited", "overnight")
            tier = tiers[idx % 3]
            haz = idx % 2 == 1
            text = (
                f"Bill of lading {bol} issued by {company}: {kg} kg of {freight} bound for {person} in {city}, "
                f"service tier {tier}, {'hazardous materials declared' if haz else 'non-hazardous cargo'}."
                if phrasing == 0 else
                f"Dispatch {bol}: {company} is shipping {kg} kg of {freight} via {tier} freight to {person} ({city}); "
                f"hazmat flag is {'true' if haz else 'false'}."
                if phrasing == 1 else
                f"Freight summary {bol} for {person} in {city} from {company}: {freight} weighing {kg} kg, "
                f"{tier} transit, {'contains hazmat items' if haz else 'standard non-hazmat'}."
            )
            schema = _schema_obj({
                "bol_number": {"type": "string"}, "carrier": {"type": "string"},
                "consignee": {"type": "string"}, "destination": {"type": "string"},
                "weight_kg": {"type": "number"},
                "service_tier": {"type": "string", "enum": ["standard", "expedited", "overnight"]},
                "hazmat": {"type": "boolean"},
            })
            exp = {
                "bol_number": bol, "carrier": company, "consignee": person,
                "destination": city, "weight_kg": kg, "service_tier": tier, "hazmat": haz,
            }
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        if variant == 1:
            customs = f"DEC-{810 + idx * 13}"
            value_usd = round(1250.0 + (idx % 15) * 340.5, 2)
            cartons = 4 + idx % 25
            text = (
                f"Customs declaration {customs} filed on {date_iso} by {company} for {cartons} cartons of {freight}, "
                f"declared customs value ${value_usd} at port {city}."
                if phrasing == 0 else
                f"Import entry {customs} ({date_iso}): {cartons} cartons containing {freight} valued at ${value_usd}, "
                f"brokered by {company} through {city}."
                if phrasing == 1 else
                f"Clearance log {customs} dated {date_iso}: {company} declared {cartons} cartons of {freight} "
                f"worth ${value_usd} arriving in {city}."
            )
            schema = _schema_obj({
                "declaration_id": {"type": "string"}, "entry_date": {"type": "string"},
                "importer": {"type": "string"}, "port": {"type": "string"},
                "cartons": {"type": "integer"}, "declared_value_usd": {"type": "number"},
            })
            exp = {
                "declaration_id": customs, "entry_date": date_iso, "importer": company,
                "port": city, "cartons": cartons, "declared_value_usd": value_usd,
            }
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        route_id = f"RT-{200 + idx * 9}"
        stops = 3 + idx % 8
        miles = 120 + (idx * 23) % 450
        on_time = idx % 3 != 0
        text = (
            f"Fleet route log {route_id}: driver {person} completed {stops} stops over {miles} miles near {city}, "
            f"{'arrived on schedule' if on_time else 'delayed by highway traffic'}."
            if phrasing == 0 else
            f"Telemetry {route_id} for {person} operating around {city}: {miles} miles driven across {stops} stops; "
            f"SLA status {'on time' if on_time else 'late'}."
            if phrasing == 1 else
            f"Courier run {route_id} assigned to {person} in {city} covered {miles} miles with {stops} drop-offs, "
            f"punctuality: {'on schedule' if on_time else 'delayed'}."
        )
        schema = _schema_obj({
            "route_id": {"type": "string"}, "driver": {"type": "string"},
            "hub": {"type": "string"}, "stops": {"type": "integer"},
            "distance_miles": {"type": "integer"}, "on_time": {"type": "boolean"},
        })
        exp = {"route_id": route_id, "driver": person, "hub": city, "stops": stops, "distance_miles": miles, "on_time": on_time}
        return _make_json_seed(seed_id, domain, lang, text, schema, exp)

    if domain == "ecommerce" and lang == "vi":
        person = _pick(_VI_PEOPLE, idx, 7, 3)
        city = _pick(_VI_CITIES, idx, 5, 4)
        products = ("Bàn phím cơ không dây", "Máy lọc không khí mini", "Ấm đun siêu tốc thủy tinh", "Ba lô chống nước 20L", "Đèn bàn học chống cận", "Cân sức khỏe điện tử")
        prod = _pick(products, idx, 5, 2)
        if variant == 0:
            order = f"ORD-{6100 + idx * 21}"
            qty = 1 + idx % 5
            unit = (3 + idx % 8) * 190000
            total = qty * unit
            methods = ("e_wallet", "cod", "bank_card")
            method_vi = {"e_wallet": "ví điện tử", "cod": "thanh toán khi nhận hàng", "bank_card": "thẻ ngân hàng"}
            pm = methods[idx % 3]
            text = (
                f"Đơn mua sắm {order}: khách hàng {person} ở {city} đặt {qty} chiếc {prod} đơn giá {unit} VND, "
                f"tổng tiền {total} VND qua {method_vi[pm]}."
                if phrasing == 0 else
                f"Xác nhận đơn {order} cho {person} ({city}): mua {qty} {prod} ({unit} VND/cái), "
                f"tổng thanh toán {total} VND bằng {method_vi[pm]}."
                if phrasing == 1 else
                f"Hóa đơn bán lẻ {order}: {person} tại {city} chọn {method_vi[pm]} cho {qty} sản phẩm {prod}, "
                f"trị giá {total} VND."
            )
            schema = _schema_obj({
                "order_id": {"type": "string"}, "buyer": {"type": "string"}, "city": {"type": "string"},
                "product": {"type": "string"}, "quantity": {"type": "integer"}, "total_vnd": {"type": "integer"},
                "payment_method": {"type": "string", "enum": ["e_wallet", "cod", "bank_card"]},
            })
            exp = {"order_id": order, "buyer": person, "city": city, "product": prod, "quantity": qty, "total_vnd": total, "payment_method": pm}
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        if variant == 1:
            ret_id = f"TH-{900 + idx * 11}"
            reasons = ("sai kích thước", "thiếu phụ kiện đi kèm", "trầy xước vỏ ngoài", "lỗi kết nối nguồn")
            reason = _pick(reasons, idx, 3, 1)
            refund = (2 + idx % 7) * 180000
            approved = idx % 2 == 0
            text = (
                f"Yêu cầu hoàn trả {ret_id} của {person}: trả lại {prod} vì lý do {reason}, "
                f"số tiền hoàn {refund} VND, trạng thái {'đã duyệt' if approved else 'đang chờ kiểm tra'}."
                if phrasing == 0 else
                f"Phiếu đổi trả {ret_id}: khách {person} gửi lại {prod} do {reason}, đề xuất hoàn {refund} VND "
                f"({'chấp thuận ngay' if approved else 'chưa duyệt'})."
                if phrasing == 1 else
                f"Hồ sơ trả hàng {ret_id} lập cho {person} về sản phẩm {prod} ({reason}); "
                f"hoàn tiền {refund} VND, kết quả xét duyệt: {'đạt' if approved else 'chờ xử lý'}."
            )
            schema = _schema_obj({
                "return_id": {"type": "string"}, "customer": {"type": "string"}, "product": {"type": "string"},
                "reason": {"type": "string"}, "refund_vnd": {"type": "integer"}, "approved": {"type": "boolean"},
            })
            exp = {"return_id": ret_id, "customer": person, "product": prod, "reason": reason, "refund_vnd": refund, "approved": approved}
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        sku = f"SKU-{2000 + idx * 13}"
        stock = 8 + (idx * 9) % 140
        discount = 5 + (idx % 5) * 5
        active = idx % 4 != 0
        text = (
            f"Cập nhật kho sàn TMĐT cho mã {sku} ({prod}): tồn kho khả dụng {stock} chiếc, "
            f"đang giảm giá {discount}%, trạng thái {'đang mở bán' if active else 'tạm ẩn'}."
            if phrasing == 0 else
            f"Danh mục {sku} - {prod}: còn {stock} sản phẩm tại kho {city}, áp dụng ưu đãi {discount}%, "
            f"{'hiển thị trên gian hàng' if active else 'ngừng hiển thị tạm thời'}."
            if phrasing == 1 else
            f"Kiểm kê mã hàng {sku} ({prod}): số lượng {stock}, mức chiết khấu {discount}%, "
            f"tình trạng kinh doanh {'hoạt động' if active else 'tạm dừng'}."
        )
        schema = _schema_obj({
            "sku": {"type": "string"}, "product": {"type": "string"},
            "stock_count": {"type": "integer"}, "discount_pct": {"type": "integer"}, "is_active": {"type": "boolean"},
        })
        exp = {"sku": sku, "product": prod, "stock_count": stock, "discount_pct": discount, "is_active": active}
        return _make_json_seed(seed_id, domain, lang, text, schema, exp)

    if domain == "ecommerce" and lang == "en":
        person = _pick(_EN_PEOPLE, idx, 7, 3)
        city = _pick(_EN_CITIES, idx, 5, 4)
        products = ("Ceramic Pour-Over Kettle", "Wireless Ergonomic Mouse", "Insulated Trail Flask", "Noise-Isolating Earbuds", "Adjustable Laptop Riser", "Smart Kitchen Scale")
        prod = _pick(products, idx, 5, 2)
        if variant == 0:
            order = f"EC-{7100 + idx * 17}"
            qty = 1 + idx % 4
            price = round(29.5 + (idx % 9) * 14.25, 2)
            gift = idx % 2 == 0
            text = (
                f"Marketplace order {order}: {person} in {city} ordered {qty} x {prod} at ${price} each, "
                f"{'gift wrapping requested' if gift else 'standard retail packaging'}."
                if phrasing == 0 else
                f"Order confirmation {order} for {person} ({city}): {qty} units of {prod}, unit price ${price}, "
                f"gift wrap={'yes' if gift else 'no'}."
                if phrasing == 1 else
                f"Purchase summary {order} placed by {person} from {city}: {prod} (qty {qty}, ${price}/unit), "
                f"{'includes gift wrap' if gift else 'no gift wrapping'}."
            )
            schema = _schema_obj({
                "order_id": {"type": "string"}, "customer": {"type": "string"}, "city": {"type": "string"},
                "item": {"type": "string"}, "quantity": {"type": "integer"}, "unit_price_usd": {"type": "number"},
                "gift_wrap": {"type": "boolean"},
            })
            exp = {"order_id": order, "customer": person, "city": city, "item": prod, "quantity": qty, "unit_price_usd": price, "gift_wrap": gift}
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        if variant == 1:
            rma = f"RMA-{550 + idx * 11}"
            conds = ("unopened", "opened", "damaged")
            cond = conds[idx % 3]
            refund = round(24.0 + (idx % 10) * 11.5, 2)
            text = (
                f"Return authorization {rma}: {person} sent back {prod} in {cond} condition for a ${refund} refund."
                if phrasing == 0 else
                f"Refund ticket {rma} submitted by {person} covering {prod}; item condition is {cond}, refund amount ${refund}."
                if phrasing == 1 else
                f"Customer {person} opened return {rma} for {prod} (condition: {cond}), total credit ${refund}."
            )
            schema = _schema_obj({
                "rma_id": {"type": "string"}, "buyer": {"type": "string"}, "product": {"type": "string"},
                "condition": {"type": "string", "enum": ["unopened", "opened", "damaged"]}, "refund_usd": {"type": "number"},
            })
            exp = {"rma_id": rma, "buyer": person, "product": prod, "condition": cond, "refund_usd": refund}
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        coupon = f"SAVE{10 + (idx % 6) * 5}"
        pct = 10 + (idx % 6) * 5
        min_spend = 40 + (idx % 5) * 15
        text = (
            f"Promotion rule {coupon}: {pct}% off orders over ${min_spend}, valid until {date_iso} for {prod}."
            if phrasing == 0 else
            f"Campaign code {coupon} grants a {pct}% discount on {prod} when cart subtotal reaches ${min_spend}, expiring {date_iso}."
            if phrasing == 1 else
            f"Voucher {coupon} gives {pct}% discount (minimum ${min_spend}) on {prod} through {date_iso}."
        )
        schema = _schema_obj({
            "promo_code": {"type": "string"}, "discount_pct": {"type": "integer"},
            "min_spend_usd": {"type": "integer"}, "expires_on": {"type": "string"},
        })
        exp = {"promo_code": coupon, "discount_pct": pct, "min_spend_usd": min_spend, "expires_on": date_iso}
        return _make_json_seed(seed_id, domain, lang, text, schema, exp)

    if domain == "fintech" and lang == "vi":
        person = _pick(_VI_PEOPLE, idx, 11, 2)
        company = _pick(_VI_COMPANIES, idx, 5, 1)
        if variant == 0:
            tx_id = f"GD-{8200 + idx * 23}"
            amt = (3 + idx % 18) * 550000
            fee = 5500 + (idx % 4) * 2200
            statuses = ("settled", "pending", "flagged")
            st_vi = {"settled": "hoàn tất", "pending": "đang xử lý", "flagged": "cần rà soát"}
            st = statuses[idx % 3]
            text = (
                f"Giao dịch chuyển khoản {tx_id}: {person} chuyển {amt} VND tới {company}, phí giao dịch {fee} VND, trạng thái {st_vi[st]}."
                if phrasing == 0 else
                f"Biên lai ngân hàng số {tx_id}: tài khoản {person} thanh toán {amt} VND cho {company} (phí {fee} VND), kết quả {st_vi[st]}."
                if phrasing == 1 else
                f"Lệnh chi {tx_id} từ {person} sang {company} với số tiền {amt} VND, lệ phí {fee} VND hiện ở trạng thái {st_vi[st]}."
            )
            schema = _schema_obj({
                "tx_id": {"type": "string"}, "sender": {"type": "string"}, "recipient": {"type": "string"},
                "amount_vnd": {"type": "integer"}, "fee_vnd": {"type": "integer"},
                "status": {"type": "string", "enum": ["settled", "pending", "flagged"]},
            })
            exp = {"tx_id": tx_id, "sender": person, "recipient": company, "amount_vnd": amt, "fee_vnd": fee, "status": st}
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        if variant == 1:
            loan_id = f"VV-{410 + idx * 13}"
            principal = (2 + idx % 10) * 15000000
            rate = round(6.5 + (idx % 7) * 0.4, 1)
            months = 12 + (idx % 4) * 6
            text = (
                f"Hợp đồng tín dụng {loan_id}: khách hàng {person} vay {principal} VND kỳ hạn {months} tháng với lãi suất {rate}%/năm."
                if phrasing == 0 else
                f"Hồ sơ giải ngân {loan_id} cho {person}: hạn mức gốc {principal} VND trong {months} tháng, lãi suất áp dụng {rate}% mỗi năm."
                if phrasing == 1 else
                f"Khoản vay {loan_id} đứng tên {person} có số tiền {principal} VND, thời hạn {months} tháng và lãi {rate}%/năm."
            )
            schema = _schema_obj({
                "loan_id": {"type": "string"}, "borrower": {"type": "string"},
                "principal_vnd": {"type": "integer"}, "term_months": {"type": "integer"}, "apr_pct": {"type": "number"},
            })
            exp = {"loan_id": loan_id, "borrower": person, "principal_vnd": principal, "term_months": months, "apr_pct": rate}
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        kyc_id = f"KYC-{300 + idx * 11}"
        tiers = ("tier_1", "tier_2", "tier_3")
        tier = tiers[idx % 3]
        passed = idx % 5 != 0
        score = round(0.72 + (idx % 6) * 0.04, 2)
        text = (
            f"Kết quả định danh {kyc_id} cho {person}: phân hạng {tier}, điểm khớp khuôn mặt {score}, "
            f"{'xác thực thành công' if passed else 'cần bổ sung giấy tờ'}."
            if phrasing == 0 else
            f"Hồ sơ eKYC {kyc_id} của {person} đạt mức {tier} với độ tin cậy {score}; "
            f"kết luận: {'đạt chuẩn' if passed else 'từ chối tạm thời'}."
            if phrasing == 1 else
            f"Kiểm tra danh tính {kyc_id} ({person}): cấp độ {tier}, chỉ số sinh trắc học {score}, "
            f"trạng thái {'đã duyệt' if passed else 'chưa đạt'}."
        )
        schema = _schema_obj({
            "kyc_id": {"type": "string"}, "applicant": {"type": "string"},
            "tier": {"type": "string", "enum": ["tier_1", "tier_2", "tier_3"]},
            "match_score": {"type": "number"}, "verified": {"type": "boolean"},
        })
        exp = {"kyc_id": kyc_id, "applicant": person, "tier": tier, "match_score": score, "verified": passed}
        return _make_json_seed(seed_id, domain, lang, text, schema, exp)

    if domain == "fintech" and lang == "en":
        person = _pick(_EN_PEOPLE, idx, 11, 2)
        company = _pick(_EN_COMPANIES, idx, 5, 1)
        if variant == 0:
            wire_id = f"WR-{9100 + idx * 19}"
            amt = round(420.5 + (idx % 14) * 215.25, 2)
            currencies = ("USD", "EUR", "SGD")
            cur = currencies[idx % 3]
            instant = idx % 2 == 0
            text = (
                f"Wire transfer {wire_id}: {person} sent {amt} {cur} to {company} on {date_iso}, "
                f"{'instant rail clearing' if instant else 'standard T+1 settlement'}."
                if phrasing == 0 else
                f"Payment record {wire_id} ({date_iso}): {amt} {cur} remitted from {person} to {company}, "
                f"instant_clearing={'true' if instant else 'false'}."
                if phrasing == 1 else
                f"Remittance {wire_id} dated {date_iso} between {person} and {company} for {amt} {cur} "
                f"({'same-second rail' if instant else 'next-day batch'})."
            )
            schema = _schema_obj({
                "wire_id": {"type": "string"}, "sender": {"type": "string"}, "beneficiary": {"type": "string"},
                "amount": {"type": "number"}, "currency": {"type": "string", "enum": ["USD", "EUR", "SGD"]},
                "instant": {"type": "boolean"},
            })
            exp = {"wire_id": wire_id, "sender": person, "beneficiary": company, "amount": amt, "currency": cur, "instant": instant}
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        if variant == 1:
            alert = f"FRD-{620 + idx * 7}"
            risk = round(0.15 + (idx % 8) * 0.1, 2)
            actions = ("allow", "step_up_mfa", "block")
            act = actions[idx % 3]
            last4 = f"{1000 + (idx * 37) % 8999}"
            text = (
                f"Card risk alert {alert}: card ending {last4} held by {person} scored {risk} risk; recommended action {act}."
                if phrasing == 0 else
                f"Fraud engine event {alert} for {person} (card *{last4}): anomaly score {risk}, disposition set to {act}."
                if phrasing == 1 else
                f"Security trigger {alert} on {person}'s card ending {last4} yielded risk {risk}, enforcement={act}."
            )
            schema = _schema_obj({
                "alert_id": {"type": "string"}, "cardholder": {"type": "string"}, "card_last4": {"type": "string"},
                "risk_score": {"type": "number"}, "action": {"type": "string", "enum": ["allow", "step_up_mfa", "block"]},
            })
            exp = {"alert_id": alert, "cardholder": person, "card_last4": last4, "risk_score": risk, "action": act}
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        inv = f"FINV-{330 + idx * 13}"
        net = round(1800.0 + (idx % 9) * 320.0, 2)
        tax = round(net * 0.08, 2)
        paid = idx % 3 != 0
        text = (
            f"Merchant payout {inv} for {company}: net amount ${net}, tax withheld ${tax}, status {'paid' if paid else 'scheduled'}."
            if phrasing == 0 else
            f"Settlement statement {inv} issued to {company}: net ${net} plus ${tax} withholding, {'disbursed' if paid else 'queued'}."
            if phrasing == 1 else
            f"Ledger entry {inv} ({company}): net payout ${net}, tax ${tax}, paid_out={'yes' if paid else 'no'}."
        )
        schema = _schema_obj({
            "statement_id": {"type": "string"}, "merchant": {"type": "string"},
            "net_usd": {"type": "number"}, "tax_usd": {"type": "number"}, "paid": {"type": "boolean"},
        })
        exp = {"statement_id": inv, "merchant": company, "net_usd": net, "tax_usd": tax, "paid": paid}
        return _make_json_seed(seed_id, domain, lang, text, schema, exp)

    if domain == "it_sre" and lang == "vi":
        person = _pick(_VI_PEOPLE, idx, 3, 4)
        services = ("payment-router", "auth-edge-worker", "sqlite-sync-daemon", "inference-proxy", "telemetry-collector", "kv-cache-node")
        svc = _pick(services, idx, 5, 1)
        regions = ("ap-southeast-1", "ap-east-1", "us-west-2")
        reg = regions[idx % 3]
        if variant == 0:
            inc = f"SC-{410 + idx * 11}"
            lat = 180 + (idx * 37) % 1400
            sevs = ("low", "medium", "high", "critical")
            sev = sevs[idx % 4]
            text = (
                f"Sự cố hạ tầng {inc} tại dịch vụ {svc} vùng {reg}: độ trễ P99 tăng lên {lat} ms, "
                f"kỹ sư trực {person} phân loại mức độ {sev}."
                if phrasing == 0 else
                f"Cảnh báo {inc} trên {svc} ({reg}): P99 đạt {lat} ms, người xử lý {person} gắn nhãn nghiêm trọng {sev}."
                if phrasing == 1 else
                f"Báo cáo trực ca {inc} của {person}: cụm {svc} khu vực {reg} có độ trễ {lat} ms, mức {sev}."
            )
            schema = _schema_obj({
                "incident_id": {"type": "string"}, "service": {"type": "string"}, "region": {"type": "string"},
                "p99_ms": {"type": "integer"}, "responder": {"type": "string"},
                "severity": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
            })
            exp = {"incident_id": inc, "service": svc, "region": reg, "p99_ms": lat, "responder": person, "severity": sev}
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        if variant == 1:
            dep = f"REL-{20 + idx}"
            replicas = 2 + idx % 6
            err_pct = round(0.05 + (idx % 5) * 0.12, 2)
            rolled_back = idx % 4 == 0
            text = (
                f"Triển khai bản phát hành {dep} cho {svc}: chạy {replicas} container, tỷ lệ lỗi {err_pct}%, "
                f"{'đã rollback khẩn cấp' if rolled_back else 'vận hành ổn định'}."
                if phrasing == 0 else
                f"Nhật ký deploy {dep} dịch vụ {svc}: {replicas} bản sao hoạt động với lỗi {err_pct}%, "
                f"rollback={'có' if rolled_back else 'không'}."
                if phrasing == 1 else
                f"Phiên bản {dep} của {svc} đang phục vụ trên {replicas} node, error rate {err_pct}%, "
                f"{'phải quay lui phiên bản cũ' if rolled_back else 'không cần quay lui'}."
            )
            schema = _schema_obj({
                "release_id": {"type": "string"}, "service": {"type": "string"},
                "replicas": {"type": "integer"}, "error_rate_pct": {"type": "number"}, "rolled_back": {"type": "boolean"},
            })
            exp = {"release_id": dep, "service": svc, "replicas": replicas, "error_rate_pct": err_pct, "rolled_back": rolled_back}
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        disk_pct = 62 + (idx * 7) % 35
        iops = 1200 + (idx % 8) * 450
        healthy = disk_pct < 85
        text = (
            f"Giám sát node lưu trữ dịch vụ {svc} vùng {reg}: dung lượng đĩa đã dùng {disk_pct}%, "
            f"tốc độ đọc ghi {iops} IOPS, trạng thái {'bình thường' if healthy else 'cảnh báo đầy đĩa'}."
            if phrasing == 0 else
            f"Chỉ số ổ cứng {svc} tại {reg}: chiếm dụng {disk_pct}%, đạt {iops} IOPS, "
            f"{'đạt ngưỡng an toàn' if healthy else 'vượt ngưỡng cảnh báo'}."
            if phrasing == 1 else
            f"Kiểm tra định kỳ {svc} ({reg}): mức sử dụng đĩa {disk_pct}%, thông lượng {iops} IOPS, "
            f"healthy={'true' if healthy else 'false'}."
        )
        schema = _schema_obj({
            "service": {"type": "string"}, "region": {"type": "string"},
            "disk_used_pct": {"type": "integer"}, "iops": {"type": "integer"}, "healthy": {"type": "boolean"},
        })
        exp = {"service": svc, "region": reg, "disk_used_pct": disk_pct, "iops": iops, "healthy": healthy}
        return _make_json_seed(seed_id, domain, lang, text, schema, exp)

    if domain == "it_sre" and lang == "en":
        person = _pick(_EN_PEOPLE, idx, 3, 4)
        services = ("edge-rate-limiter", "d1-replica-sync", "gpu-router-api", "audit-log-ingestor", "token-budget-guard", "model-registry-svc")
        svc = _pick(services, idx, 5, 1)
        regions = ("us-east-1", "eu-central-1", "ap-southeast-1")
        reg = regions[idx % 3]
        if variant == 0:
            pg_id = f"PG-{1100 + idx * 17}"
            cpu = 55 + (idx * 9) % 42
            mem_gb = round(3.2 + (idx % 7) * 1.1, 1)
            acked = idx % 2 == 0
            text = (
                f"Pager alert {pg_id} on {svc} in {reg}: CPU at {cpu}%, memory {mem_gb} GB, "
                f"{'acknowledged by ' + person if acked else 'unacknowledged by ' + person}."
                if phrasing == 0 else
                f"Monitoring event {pg_id} ({svc}/{reg}): {cpu}% CPU and {mem_gb} GB RAM observed; "
                f"on-call {person} acked={'true' if acked else 'false'}."
                if phrasing == 1 else
                f"Telemetry spike {pg_id} affecting {svc} ({reg}): {cpu}% CPU, {mem_gb} GB memory; "
                f"{person} {'acknowledged the page' if acked else 'has not acknowledged yet'}."
            )
            schema = _schema_obj({
                "page_id": {"type": "string"}, "service": {"type": "string"}, "region": {"type": "string"},
                "cpu_pct": {"type": "integer"}, "memory_gb": {"type": "number"}, "acknowledged": {"type": "boolean"},
            })
            exp = {"page_id": pg_id, "service": svc, "region": reg, "cpu_pct": cpu, "memory_gb": mem_gb, "acknowledged": acked}
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        if variant == 1:
            chg = f"CHG-{880 + idx * 9}"
            ver = f"v{2 + idx % 4}.{idx % 10}.{1 + idx % 5}"
            duration_s = 35 + (idx * 13) % 180
            text = (
                f"Change record {chg}: {person} promoted {svc} to {ver} in {reg}; rollout finished in {duration_s} seconds."
                if phrasing == 0 else
                f"Deployment log {chg} for {svc} ({reg}): version {ver} rolled out by {person} in {duration_s}s."
                if phrasing == 1 else
                f"Release {chg} executed by {person}: {svc} updated to {ver} across {reg} within {duration_s} seconds."
            )
            schema = _schema_obj({
                "change_id": {"type": "string"}, "operator": {"type": "string"}, "service": {"type": "string"},
                "version": {"type": "string"}, "duration_sec": {"type": "integer"},
            })
            exp = {"change_id": chg, "operator": person, "service": svc, "version": ver, "duration_sec": duration_s}
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        slo_id = f"SLO-{50 + idx}"
        avail = round(99.85 + (idx % 12) * 0.01, 2)
        budget_rem = 15 + (idx * 7) % 80
        breached = avail < 99.9
        text = (
            f"Weekly reliability digest {slo_id} for {svc}: availability {avail}%, error budget remaining {budget_rem}%, "
            f"{'SLO breached' if breached else 'within target'}."
            if phrasing == 0 else
            f"Reliability score {slo_id} ({svc}): {avail}% uptime with {budget_rem}% error budget left, "
            f"breached={'yes' if breached else 'no'}."
            if phrasing == 1 else
            f"Service {svc} report {slo_id} recorded {avail}% availability and {budget_rem}% remaining budget "
            f"({'breach detected' if breached else 'healthy'})."
        )
        schema = _schema_obj({
            "slo_id": {"type": "string"}, "service": {"type": "string"},
            "availability_pct": {"type": "number"}, "error_budget_remaining_pct": {"type": "integer"},
            "breached": {"type": "boolean"},
        })
        exp = {"slo_id": slo_id, "service": svc, "availability_pct": avail, "error_budget_remaining_pct": budget_rem, "breached": breached}
        return _make_json_seed(seed_id, domain, lang, text, schema, exp)

    if domain == "booking" and lang == "vi":
        person = _pick(_VI_PEOPLE, idx, 9, 5)
        city = _pick(_VI_CITIES, idx, 3, 6)
        if variant == 0:
            res_id = f"DP-{330 + idx * 13}"
            nights = 1 + idx % 6
            guests = 1 + idx % 4
            price = nights * (1100000 + (idx % 5) * 250000)
            breakfast = idx % 2 == 0
            text = (
                f"Đặt phòng {res_id} tại {city}: khách {person} đặt cho {guests} người ở {nights} đêm từ {date_vn}, "
                f"tổng tiền {price} VND, {'đã bao gồm bữa sáng' if breakfast else 'không kèm ăn sáng'}."
                if phrasing == 0 else
                f"Phiếu lưu trú {res_id}: {person} nhận phòng tại {city} ngày {date_vn} ({nights} đêm, {guests} khách), "
                f"chi phí {price} VND ({'có ăn sáng' if breakfast else 'tự túc ăn sáng'})."
                if phrasing == 1 else
                f"Xác nhận chỗ nghỉ {res_id} ở {city} cho đoàn {guests} người do {person} đại diện từ {date_vn} "
                f"trong {nights} đêm, tổng {price} VND, {'kèm buffet sáng' if breakfast else 'chỉ gồm phòng'}."
            )
            schema = _schema_obj({
                "reservation_id": {"type": "string"}, "guest_name": {"type": "string"}, "location": {"type": "string"},
                "checkin_date": {"type": "string"}, "nights": {"type": "integer"}, "guests": {"type": "integer"},
                "total_vnd": {"type": "integer"}, "breakfast_included": {"type": "boolean"},
            })
            exp = {
                "reservation_id": res_id, "guest_name": person, "location": city, "checkin_date": date_iso,
                "nights": nights, "guests": guests, "total_vnd": price, "breakfast_included": breakfast,
            }
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        if variant == 1:
            tkt = f"VK-{710 + idx * 11}"
            pairs = (("HAN", "SGN"), ("DAD", "CXR"), ("HPH", "PQC"), ("SGN", "DLI"))
            orig, dest = pairs[idx % len(pairs)]
            cabins = ("economy", "premium_economy", "business")
            cabin_vi = {"economy": "phổ thông", "premium_economy": "phổ thông đặc biệt", "business": "thương gia"}
            cab = cabins[idx % 3]
            bag = 20 + (idx % 3) * 10
            text = (
                f"Vé điện tử {tkt} hành khách {person}: chặng {orig} đến {dest} ngày {date_vn}, "
                f"hạng {cabin_vi[cab]}, hành lý ký gửi {bag} kg."
                if phrasing == 0 else
                f"Chuyến bay {tkt} ngày {date_vn} từ {orig} tới {dest} cho {person}, "
                f"khoang {cabin_vi[cab]} kèm {bag} kg hành lý."
                if phrasing == 1 else
                f"Mã đặt chỗ {tkt}: {person} bay tuyến {orig}-{dest} vào {date_vn}, hạng ghế {cabin_vi[cab]}, tiêu chuẩn {bag} kg ký gửi."
            )
            schema = _schema_obj({
                "ticket_id": {"type": "string"}, "passenger": {"type": "string"},
                "origin": {"type": "string"}, "destination": {"type": "string"},
                "flight_date": {"type": "string"},
                "cabin": {"type": "string", "enum": ["economy", "premium_economy", "business"]},
                "baggage_kg": {"type": "integer"},
            })
            exp = {"ticket_id": tkt, "passenger": person, "origin": orig, "destination": dest, "flight_date": date_iso, "cabin": cab, "baggage_kg": bag}
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        tour_id = f"TR-{120 + idx * 7}"
        seats = 2 + idx % 10
        guide = idx % 2 == 1
        text = (
            f"Đăng ký tour {tour_id} khám phá {city} khởi hành {date_vn}: trưởng nhóm {person} đặt {seats} suất, "
            f"{'có hướng dẫn viên riêng' if guide else 'ghép đoàn chung'}."
            if phrasing == 0 else
            f"Lịch trình {tour_id} tại {city} ngày {date_vn} cho {seats} khách do {person} đặt; "
            f"{'kèm hướng dẫn viên riêng' if guide else 'không thuê HDV riêng'}."
            if phrasing == 1 else
            f"Phiếu giữ chỗ {tour_id} đi {city} ({date_vn}): {person} đăng ký {seats} chỗ, {'hướng dẫn viên riêng' if guide else 'đoàn ghép'}."
        )
        schema = _schema_obj({
            "tour_id": {"type": "string"}, "lead_guest": {"type": "string"}, "destination": {"type": "string"},
            "start_date": {"type": "string"}, "seats": {"type": "integer"}, "private_guide": {"type": "boolean"},
        })
        exp = {"tour_id": tour_id, "lead_guest": person, "destination": city, "start_date": date_iso, "seats": seats, "private_guide": guide}
        return _make_json_seed(seed_id, domain, lang, text, schema, exp)

    if domain == "booking" and lang == "en":
        person = _pick(_EN_PEOPLE, idx, 9, 5)
        city = _pick(_EN_CITIES, idx, 3, 6)
        if variant == 0:
            bk = f"BKG-{4500 + idx * 17}"
            nights = 1 + idx % 5
            rate = round(115.0 + (idx % 7) * 28.5, 2)
            refundable = idx % 2 == 0
            text = (
                f"Lodging booking {bk} in {city} for {person}: {nights} nights starting {date_iso} at ${rate}/night, "
                f"{'free cancellation included' if refundable else 'non-refundable rate'}."
                if phrasing == 0 else
                f"Stay confirmation {bk} ({city}): guest {person}, check-in {date_iso} for {nights} nights, "
                f"nightly rate ${rate}, refundable={'true' if refundable else 'false'}."
                if phrasing == 1 else
                f"Reservation {bk} under {person} in {city} from {date_iso} ({nights} nights at ${rate}/night), "
                f"{'refundable booking' if refundable else 'strict non-refundable'}."
            )
            schema = _schema_obj({
                "booking_id": {"type": "string"}, "guest": {"type": "string"}, "city": {"type": "string"},
                "checkin_date": {"type": "string"}, "nights": {"type": "integer"},
                "nightly_rate_usd": {"type": "number"}, "refundable": {"type": "boolean"},
            })
            exp = {"booking_id": bk, "guest": person, "city": city, "checkin_date": date_iso, "nights": nights, "nightly_rate_usd": rate, "refundable": refundable}
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        if variant == 1:
            car_id = f"CAR-{610 + idx * 11}"
            classes = ("compact", "suv", "ev_sedan")
            cls = classes[idx % 3]
            days = 2 + idx % 8
            gps = idx % 3 == 0
            text = (
                f"Rental agreement {car_id}: {person} reserved a {cls} vehicle in {city} for {days} days, "
                f"{'with GPS unit' if gps else 'without GPS add-on'}."
                if phrasing == 0 else
                f"Car hire {car_id} at {city} branch for {person}: {days}-day {cls} class rental, gps_addon={'yes' if gps else 'no'}."
                if phrasing == 1 else
                f"Fleet reservation {car_id} issued to {person} ({city}): {cls} for {days} days, {'GPS included' if gps else 'no GPS'}."
            )
            schema = _schema_obj({
                "rental_id": {"type": "string"}, "driver": {"type": "string"}, "pickup_city": {"type": "string"},
                "vehicle_class": {"type": "string", "enum": ["compact", "suv", "ev_sedan"]},
                "days": {"type": "integer"}, "gps_included": {"type": "boolean"},
            })
            exp = {"rental_id": car_id, "driver": person, "pickup_city": city, "vehicle_class": cls, "days": days, "gps_included": gps}
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        conf = f"MTG-{310 + idx * 9}"
        attendees = 4 + (idx * 3) % 24
        av_needed = idx % 2 == 1
        text = (
            f"Conference room booking {conf} in {city}: organizer {person} scheduled {attendees} attendees on {date_iso}, "
            f"{'projector and mic required' if av_needed else 'no AV equipment needed'}."
            if phrasing == 0 else
            f"Event space request {conf} ({city}, {date_iso}): {person} expects {attendees} participants; av_support={'true' if av_needed else 'false'}."
            if phrasing == 1 else
            f"Room hold {conf} by {person} at {city} office for {date_iso} ({attendees} seats), {'AV gear requested' if av_needed else 'standard room only'}."
        )
        schema = _schema_obj({
            "meeting_id": {"type": "string"}, "organizer": {"type": "string"}, "location": {"type": "string"},
            "event_date": {"type": "string"}, "attendees": {"type": "integer"}, "av_required": {"type": "boolean"},
        })
        exp = {"meeting_id": conf, "organizer": person, "location": city, "event_date": date_iso, "attendees": attendees, "av_required": av_needed}
        return _make_json_seed(seed_id, domain, lang, text, schema, exp)

    if domain == "hr" and lang == "vi":
        person = _pick(_VI_PEOPLE, idx, 13, 1)
        backup = _pick(_VI_PEOPLE, idx, 7, 8)
        depts = ("Kỹ thuật Nền tảng", "Vận hành Dữ liệu", "Tài chính Kế toán", "An ninh Mạng", "Sản phẩm Số", "Nhân sự Tuyển dụng")
        dept = _pick(depts, idx, 5, 2)
        if variant == 0:
            emp_id = f"NS-{1100 + idx * 7}"
            days = 1 + idx % 5
            leave_types = ("annual", "sick", "parental")
            lt_vi = {"annual": "phép năm", "sick": "nghỉ ốm", "parental": "thai sản"}
            lt = leave_types[idx % 3]
            text = (
                f"Đơn nghỉ {lt_vi[lt]} của nhân sự {person} (mã {emp_id}, phòng {dept}): xin nghỉ {days} ngày từ {date_vn}, "
                f"người nhận bàn giao là {backup}."
                if phrasing == 0 else
                f"Phiếu xin vắng mặt mã {emp_id} - {person} thuộc bộ phận {dept}: nghỉ {lt_vi[lt]} {days} ngày bắt đầu {date_vn}, "
                f"bàn giao công việc cho {backup}."
                if phrasing == 1 else
                f"Thông báo nghỉ phép ({lt_vi[lt]}): {person} ({emp_id}, {dept}) nghỉ {days} ngày kể từ {date_vn}, {backup} hỗ trợ thay."
            )
            schema = _schema_obj({
                "employee_id": {"type": "string"}, "employee_name": {"type": "string"}, "department": {"type": "string"},
                "leave_type": {"type": "string", "enum": ["annual", "sick", "parental"]},
                "days": {"type": "integer"}, "backup_person": {"type": "string"},
            })
            exp = {"employee_id": emp_id, "employee_name": person, "department": dept, "leave_type": lt, "days": days, "backup_person": backup}
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        if variant == 1:
            cand = f"UV-{420 + idx * 9}"
            exp_years = 2 + idx % 8
            salary = (22 + idx % 20) * 1000000
            remote_ok = idx % 2 == 0
            text = (
                f"Hồ sơ ứng viên {cand}: {person} ứng tuyển phòng {dept} với {exp_years} năm kinh nghiệm, "
                f"mức lương đề nghị {salary} VND, {'đồng ý làm việc từ xa' if remote_ok else 'yêu cầu làm tại văn phòng'}."
                if phrasing == 0 else
                f"Đánh giá phỏng vấn {cand} ({person} - {dept}): thâm niên {exp_years} năm, kỳ vọng {salary} VND/tháng, "
                f"remote={'có' if remote_ok else 'không'}."
                if phrasing == 1 else
                f"Phiếu tuyển dụng {cand}: ứng viên {person} vào bộ phận {dept}, {exp_years} năm kinh nghiệm, thu nhập {salary} VND, "
                f"{'làm từ xa' if remote_ok else 'làm trực tiếp'}."
            )
            schema = _schema_obj({
                "candidate_id": {"type": "string"}, "name": {"type": "string"}, "department": {"type": "string"},
                "years_exp": {"type": "integer"}, "expected_salary_vnd": {"type": "integer"}, "remote": {"type": "boolean"},
            })
            exp = {"candidate_id": cand, "name": person, "department": dept, "years_exp": exp_years, "expected_salary_vnd": salary, "remote": remote_ok}
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        rev_id = f"DG-{500 + idx * 11}"
        score = round(3.4 + (idx % 15) * 0.1, 1)
        promoted = score >= 4.2
        text = (
            f"Đánh giá định kỳ {rev_id} của {person} ({dept}): điểm KPI đạt {score}/5.0, "
            f"{'đề xuất thăng bậc' if promoted else 'giữ nguyên cấp bậc hiện tại'}."
            if phrasing == 0 else
            f"Kết quả xét duyệt {rev_id}: nhân viên {person} phòng {dept} ghi nhận {score} điểm, "
            f"promotion={'true' if promoted else 'false'}."
            if phrasing == 1 else
            f"Biên bản KPI {rev_id} dành cho {person} thuộc {dept}: tổng điểm {score}, {'đủ điều kiện nâng bậc' if promoted else 'chưa nâng bậc'}."
        )
        schema = _schema_obj({
            "review_id": {"type": "string"}, "employee": {"type": "string"}, "department": {"type": "string"},
            "kpi_score": {"type": "number"}, "recommended_promotion": {"type": "boolean"},
        })
        exp = {"review_id": rev_id, "employee": person, "department": dept, "kpi_score": score, "recommended_promotion": promoted}
        return _make_json_seed(seed_id, domain, lang, text, schema, exp)

    if domain == "hr" and lang == "en":
        person = _pick(_EN_PEOPLE, idx, 13, 1)
        depts = ("Platform Engineering", "Applied ML", "Revenue Operations", "Security Governance", "People Analytics", "Product Design")
        dept = _pick(depts, idx, 5, 2)
        if variant == 0:
            req = f"REQ-{710 + idx * 13}"
            modes = ("remote", "hybrid", "onsite")
            mode = modes[idx % 3]
            headcount = 1 + idx % 4
            budget_k = 110 + (idx % 8) * 15
            text = (
                f"Hiring requisition {req} opened by {person} in {dept}: {headcount} {mode} positions, base band ${budget_k}k."
                if phrasing == 0 else
                f"Headcount request {req} ({dept}, sponsor {person}): approve {headcount} {mode} hires capped at ${budget_k}k."
                if phrasing == 1 else
                f"Staffing ticket {req} submitted by {person} for {dept}: {headcount} openings ({mode}), salary cap ${budget_k}k."
            )
            schema = _schema_obj({
                "req_id": {"type": "string"}, "hiring_manager": {"type": "string"}, "department": {"type": "string"},
                "work_mode": {"type": "string", "enum": ["remote", "hybrid", "onsite"]},
                "headcount": {"type": "integer"}, "max_salary_k_usd": {"type": "integer"},
            })
            exp = {"req_id": req, "hiring_manager": person, "department": dept, "work_mode": mode, "headcount": headcount, "max_salary_k_usd": budget_k}
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        if variant == 1:
            onb = f"ONB-{310 + idx * 7}"
            laptops = ("MacBook Pro 14", "ThinkPad X1 Carbon", "MacBook Air 15")
            laptop = laptops[idx % 3]
            badge = idx % 2 == 0
            text = (
                f"Onboarding checklist {onb} for {person} joining {dept} on {date_iso}: provision {laptop}, "
                f"{'issue office badge' if badge else 'remote-only access'}."
                if phrasing == 0 else
                f"New hire setup {onb} ({person}, {dept}, start {date_iso}): hardware={laptop}, physical_badge={'true' if badge else 'false'}."
                if phrasing == 1 else
                f"Starter ticket {onb} starting {date_iso}: {person} in {dept} needs a {laptop}; {'badge required' if badge else 'no building badge'}."
            )
            schema = _schema_obj({
                "onboarding_id": {"type": "string"}, "new_hire": {"type": "string"}, "department": {"type": "string"},
                "start_date": {"type": "string"}, "laptop_model": {"type": "string"}, "badge_required": {"type": "boolean"},
            })
            exp = {"onboarding_id": onb, "new_hire": person, "department": dept, "start_date": date_iso, "laptop_model": laptop, "badge_required": badge}
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        tr_id = f"TRN-{220 + idx * 9}"
        hours = 4 + (idx % 6) * 2
        cert = idx % 3 != 0
        text = (
            f"Training log {tr_id}: {person} ({dept}) completed {hours} hours of compliance training on {date_iso}, "
            f"{'certificate earned' if cert else 'pending final quiz'}."
            if phrasing == 0 else
            f"Learning record {tr_id} for {person} in {dept} dated {date_iso}: {hours}h logged, certified={'yes' if cert else 'no'}."
            if phrasing == 1 else
            f"Workshop {tr_id} ({date_iso}): {person} from {dept} finished {hours} training hours, {'passed certification' if cert else 'incomplete'}."
        )
        schema = _schema_obj({
            "training_id": {"type": "string"}, "employee": {"type": "string"}, "department": {"type": "string"},
            "hours": {"type": "integer"}, "certified": {"type": "boolean"},
        })
        exp = {"training_id": tr_id, "employee": person, "department": dept, "hours": hours, "certified": cert}
        return _make_json_seed(seed_id, domain, lang, text, schema, exp)

    if domain == "customer_support" and lang == "vi":
        person = _pick(_VI_PEOPLE, idx, 17, 2)
        channels = ("chat", "email", "phone")
        ch_vi = {"chat": "trò chuyện trực tuyến", "email": "thư điện tử", "phone": "tổng đài điện thoại"}
        ch = channels[idx % 3]
        issues = ("không nhận được mã OTP", "lỗi đồng bộ hóa đơn", "treo màn hình thanh toán", "không xuất được báo cáo PDF", "sai phân quyền tài khoản")
        issue = _pick(issues, idx, 3, 1)
        if variant == 0:
            tk = f"HT-{2100 + idx * 13}"
            prios = ("low", "normal", "urgent")
            pr_vi = {"low": "thấp", "normal": "bình thường", "urgent": "khẩn cấp"}
            pr = prios[idx % 3]
            text = (
                f"Phiếu hỗ trợ {tk} qua {ch_vi[ch]}: khách hàng {person} báo lỗi {issue}, mức ưu tiên {pr_vi[pr]}."
                if phrasing == 0 else
                f"Yêu cầu {tk} tiếp nhận từ {ch_vi[ch]} của {person}: gặp sự cố {issue}, gắn độ ưu tiên {pr_vi[pr]}."
                if phrasing == 1 else
                f"Ticket {tk}: {person} liên hệ qua {ch_vi[ch]} phản ánh tình trạng {issue}, xử lý ở mức {pr_vi[pr]}."
            )
            schema = _schema_obj({
                "ticket_id": {"type": "string"}, "customer": {"type": "string"},
                "channel": {"type": "string", "enum": ["chat", "email", "phone"]},
                "issue": {"type": "string"},
                "priority": {"type": "string", "enum": ["low", "normal", "urgent"]},
            })
            exp = {"ticket_id": tk, "customer": person, "channel": ch, "issue": issue, "priority": pr}
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        if variant == 1:
            csat_id = f"CSAT-{310 + idx * 7}"
            rating = 1 + idx % 5
            resolved = rating >= 3
            text = (
                f"Khảo sát hài lòng {csat_id}: khách {person} chấm {rating} sao sau khi phản ánh {issue}, "
                f"{'vấn đề đã được giải quyết' if resolved else 'cần bộ phận kỹ thuật gọi lại'}."
                if phrasing == 0 else
                f"Đánh giá {csat_id} từ {person} về xử lý {issue}: điểm {rating}/5, trạng thái {'đã xong' if resolved else 'chưa xong'}."
                if phrasing == 1 else
                f"Phản hồi chất lượng {csat_id}: {person} đánh giá {rating} sao cho ca {issue}, resolved={'true' if resolved else 'false'}."
            )
            schema = _schema_obj({
                "survey_id": {"type": "string"}, "customer": {"type": "string"},
                "rating": {"type": "integer"}, "resolved": {"type": "boolean"},
            })
            exp = {"survey_id": csat_id, "customer": person, "rating": rating, "resolved": resolved}
            return _make_json_seed(seed_id, domain, lang, text, schema, exp)
        esc = f"ESC-{510 + idx * 11}"
        mins = 15 + (idx * 5) % 90
        vip = idx % 2 == 0
        text = (
            f"Chuyển cấp xử lý {esc} cho ca {issue} của {person}: thời gian chờ hiện tại {mins} phút, "
            f"{'khách hàng VIP' if vip else 'khách hàng tiêu chuẩn'}."
            if phrasing == 0 else
            f"Cảnh báo SLA hỗ trợ {esc}: tài khoản {person} ({'hạng VIP' if vip else 'hạng thường'}) chờ {mins} phút vì {issue}."
            if phrasing == 1 else
            f"Hồ sơ leo thang {esc} của {person} liên quan {issue} đã trôi qua {mins} phút, vip={'có' if vip else 'không'}."
        )
        schema = _schema_obj({
            "escalation_id": {"type": "string"}, "customer": {"type": "string"},
            "wait_minutes": {"type": "integer"}, "is_vip": {"type": "boolean"},
        })
        exp = {"escalation_id": esc, "customer": person, "wait_minutes": mins, "is_vip": vip}
        return _make_json_seed(seed_id, domain, lang, text, schema, exp)

    # customer_support + en
    person = _pick(_EN_PEOPLE, idx, 17, 2)
    company = _pick(_EN_COMPANIES, idx, 7, 3)
    issues = ("SSO SAML assertion mismatch", "CSV export timeout on large tables", "duplicate webhook deliveries", "invoice tax rounding discrepancy", "API rate limit spike")
    issue = _pick(issues, idx, 3, 1)
    if variant == 0:
        tk = f"SUP-{3200 + idx * 13}"
        tiers = ("free", "pro", "enterprise")
        tier = tiers[idx % 3]
        repro = idx % 2 == 0
        text = (
            f"Support case {tk} opened by {person} ({company}, {tier} tier): reported '{issue}', "
            f"{'steps to reproduce attached' if repro else 'no reproduction steps provided'}."
            if phrasing == 0 else
            f"Helpdesk ticket {tk} from {company} contact {person} on {tier} plan regarding {issue}; "
            f"reproducible={'true' if repro else 'false'}."
            if phrasing == 1 else
            f"Case {tk} ({tier} account {company}): {person} flagged {issue}, {'includes repro steps' if repro else 'missing repro'}."
        )
        schema = _schema_obj({
            "case_id": {"type": "string"}, "contact": {"type": "string"}, "company": {"type": "string"},
            "plan": {"type": "string", "enum": ["free", "pro", "enterprise"]},
            "issue": {"type": "string"}, "has_repro": {"type": "boolean"},
        })
        exp = {"case_id": tk, "contact": person, "company": company, "plan": tier, "issue": issue, "has_repro": repro}
        return _make_json_seed(seed_id, domain, lang, text, schema, exp)
    if variant == 1:
        sla_id = f"SLA-{410 + idx * 7}"
        resp_min = 8 + (idx * 7) % 50
        met = resp_min <= 30
        text = (
            f"SLA audit {sla_id} for {company} ({person}): first response took {resp_min} minutes on {issue}, "
            f"{'SLA target met' if met else 'SLA target missed'}."
            if phrasing == 0 else
            f"Response metric {sla_id} ({company}): {person} waited {resp_min} min for {issue}; sla_met={'yes' if met else 'no'}."
            if phrasing == 1 else
            f"Support timer {sla_id} logged {resp_min} minutes to reply to {person} at {company} about {issue} ({'passed' if met else 'breached'})."
        )
        schema = _schema_obj({
            "audit_id": {"type": "string"}, "company": {"type": "string"},
            "first_response_min": {"type": "integer"}, "sla_met": {"type": "boolean"},
        })
        exp = {"audit_id": sla_id, "company": company, "first_response_min": resp_min, "sla_met": met}
        return _make_json_seed(seed_id, domain, lang, text, schema, exp)
    fb_id = f"FBK-{610 + idx * 11}"
    nps = 4 + idx % 7
    followup = nps <= 6
    text = (
        f"NPS survey {fb_id} from {person} at {company}: score {nps}/10 citing {issue}, "
        f"{'follow-up call scheduled' if followup else 'no follow-up needed'}."
        if phrasing == 0 else
        f"Customer pulse {fb_id} ({company}, {person}): rated {nps} out of 10 due to {issue}, followup={'true' if followup else 'false'}."
        if phrasing == 1 else
        f"Feedback {fb_id} submitted by {person} ({company}) gave score {nps} on {issue}; {'assigned for outreach' if followup else 'closed'}."
    )
    schema = _schema_obj({
        "feedback_id": {"type": "string"}, "contact": {"type": "string"}, "company": {"type": "string"},
        "nps_score": {"type": "integer"}, "needs_followup": {"type": "boolean"},
    })
    exp = {"feedback_id": fb_id, "contact": person, "company": company, "nps_score": nps, "needs_followup": followup}
    return _make_json_seed(seed_id, domain, lang, text, schema, exp)


# ---------------------------------------------------------------------------
# Per-domain tool-call builders (2 tools x 2 varied phrasings each)
# ---------------------------------------------------------------------------

def _build_tool_call(domain: str, lang: str, idx: int, seed_id: str) -> dict[str, Any]:
    variant = idx % 2
    phrasing = (idx // 2) % 4
    day = 2 + (idx * 3) % 26
    month = 1 + (idx * 5) % 12
    date_iso = f"2027-{month:02d}-{day:02d}"
    date_vn = f"{day:02d}/{month:02d}/2027"

    if domain == "logistics" and lang == "vi":
        city_a = _pick(_VI_CITIES, idx, 5, 0)
        city_b = _pick(_VI_CITIES, idx, 7, 3)
        person = _pick(_VI_PEOPLE, idx, 3, 1)
        if variant == 0:
            code = f"VAN-{300 + idx * 9}"
            hub = city_a.split(",")[0]
            text = (
                f"Cập nhật trạng thái vận đơn {code} đang lưu tại trạm {hub} thành 'in_transit'."
                if phrasing == 0 else
                f"Chuyển tình trạng gói hàng {code} ở kho {hub} sang đang vận chuyển ('in_transit') giúp điều phối viên {person}."
                if phrasing == 1 else
                f"Nhờ hệ thống đánh dấu vận đơn {code} vừa rời bưu cục {hub} sang trạng thái 'in_transit'."
                if phrasing == 2 else
                f"Xác nhận xe tải của {person} đã nhận mã {code} tại {hub}, hãy đổi trạng thái sang 'in_transit'."
            )
            tools = _tool_def("update_shipment_status", "Cập nhật trạng thái vận đơn", {
                "waybill_id": {"type": "string"}, "hub_name": {"type": "string"},
                "status": {"type": "string", "enum": ["received", "in_transit", "delivered"]},
            })
            return _make_tool_seed(seed_id, domain, lang, text, tools, {
                "name": "update_shipment_status",
                "arguments": {"waybill_id": code, "hub_name": hub, "status": "in_transit"},
            })
        weight = round(1.5 + (idx % 9) * 1.2, 1)
        text = (
            f"Điều xe tải nhẹ nhận {weight} kg hàng từ {city_a} giao tới {city_b} vào ngày {date_vn}."
            if phrasing == 0 else
            f"Tạo lệnh điều phối cho {person} lấy kiện hàng {weight} kg tại {city_a} chuyển đến {city_b} ngày {date_vn}."
            if phrasing == 1 else
            f"Lên lịch thu gom {weight} kg bưu kiện ở {city_a} để vận chuyển về {city_b} trong ngày {date_vn}."
            if phrasing == 2 else
            f"Cần xe trung chuyển ghé {city_a} nhận {weight} kg hàng gửi đi {city_b} vào sáng {date_vn}."
        )
        tools = _tool_def("schedule_pickup", "Đặt lịch xe lấy hàng", {
            "origin": {"type": "string"}, "destination": {"type": "string"},
            "weight_kg": {"type": "number"}, "pickup_date": {"type": "string"},
        })
        return _make_tool_seed(seed_id, domain, lang, text, tools, {
            "name": "schedule_pickup",
            "arguments": {"origin": city_a, "destination": city_b, "weight_kg": weight, "pickup_date": date_iso},
        })

    if domain == "logistics" and lang == "en":
        city_a = _pick(_EN_CITIES, idx, 5, 1)
        city_b = _pick(_EN_CITIES, idx, 7, 4)
        person = _pick(_EN_PEOPLE, idx, 3, 2)
        if variant == 0:
            cid = f"CNT-{510 + idx * 11}"
            text = (
                f"Check customs hold status for container {cid} docked at {city_a}."
                if phrasing == 0 else
                f"Look up clearance state on container {cid} currently sitting in {city_a} per {person}'s request."
                if phrasing == 1 else
                f"Query port inspection flags for freight container {cid} at {city_a}."
                if phrasing == 2 else
                f"Verify whether customs released container {cid} inside {city_a} terminal."
            )
            tools = _tool_def("check_customs_hold", "Check container customs status", {
                "container_id": {"type": "string"}, "port": {"type": "string"},
            })
            return _make_tool_seed(seed_id, domain, lang, text, tools, {
                "name": "check_customs_hold", "arguments": {"container_id": cid, "port": city_a},
            })
        pallets = 4 + idx % 16
        text = (
            f"Reserve {pallets} cold-chain pallet slots from {city_a} to {city_b} departing {date_iso}."
            if phrasing == 0 else
            f"Book reefer capacity for {pallets} pallets on the {city_a} to {city_b} lane for {date_iso}."
            if phrasing == 1 else
            f"Allocate {pallets} temperature-controlled pallet spaces leaving {city_a} for {city_b} on {date_iso}."
            if phrasing == 2 else
            f"{person} needs {pallets} refrigerated pallet spots scheduled from {city_a} toward {city_b} on {date_iso}."
        )
        tools = _tool_def("book_freight_capacity", "Reserve freight capacity", {
            "origin": {"type": "string"}, "destination": {"type": "string"},
            "pallets": {"type": "integer"}, "ship_date": {"type": "string"},
        })
        return _make_tool_seed(seed_id, domain, lang, text, tools, {
            "name": "book_freight_capacity",
            "arguments": {"origin": city_a, "destination": city_b, "pallets": pallets, "ship_date": date_iso},
        })

    if domain == "ecommerce" and lang == "vi":
        person = _pick(_VI_PEOPLE, idx, 5, 2)
        if variant == 0:
            sku = f"SP-{4100 + idx * 13}"
            qty = 10 + (idx % 8) * 5
            wh = _pick(_VI_CITIES, idx, 3, 2).split(",")[0]
            text = (
                f"Bổ sung tồn kho {qty} sản phẩm cho mã {sku} tại kho {wh}."
                if phrasing == 0 else
                f"Cộng thêm {qty} đơn vị hàng {sku} vào kho hàng {wh} theo phiếu kiểm của {person}."
                if phrasing == 1 else
                f"Nhập kho bổ sung {qty} chiếc thuộc mã {sku} tại chi nhánh {wh}."
                if phrasing == 2 else
                f"Thủ kho {person} báo đã nhận thêm {qty} sản phẩm mã {sku} tại điểm lưu trữ {wh}, hãy cập nhật số lượng."
            )
            tools = _tool_def("restock_sku", "Cập nhật số lượng tồn kho", {
                "sku": {"type": "string"}, "warehouse": {"type": "string"}, "quantity_delta": {"type": "integer"},
            })
            return _make_tool_seed(seed_id, domain, lang, text, tools, {
                "name": "restock_sku", "arguments": {"sku": sku, "warehouse": wh, "quantity_delta": qty},
            })
        oid = f"DH-{710 + idx * 17}"
        amt = (2 + idx % 6) * 250000
        reasons_vi = (
            ("khách hủy trước khi giao", "customer canceled before dispatch"),
            ("trùng đơn đặt hàng trên ứng dụng", "duplicate app order"),
            ("thay đổi địa chỉ nhận ngoài vùng phục vụ", "address outside delivery zone"),
            ("hết hàng tại kho gần nhất", "out of stock at nearest warehouse"),
        )
        reason_vi, reason_en = _pick(reasons_vi, idx, 1, 0)
        text = (
            f"Hoàn tiền {amt} VND cho đơn hàng {oid} của {person} với lý do {reason_vi}."
            if phrasing == 0 else
            f"Thực hiện hoàn trả {amt} VND về ví của {person} cho đơn {oid} do {reason_vi}."
            if phrasing == 1 else
            f"Tạo lệnh hoàn phí {amt} VND áp dụng cho mã đơn {oid} vì {reason_vi}."
            if phrasing == 2 else
            f"Bộ phận chăm sóc khách hàng duyệt hoàn {amt} VND cho đơn {oid} (khách {person}: {reason_vi})."
        )
        tools = _tool_def("issue_order_refund", "Hoàn tiền đơn hàng", {
            "order_id": {"type": "string"}, "amount_vnd": {"type": "integer"}, "reason": {"type": "string"},
        })
        return _make_tool_seed(seed_id, domain, lang, text, tools, {
            "name": "issue_order_refund",
            "arguments": {"order_id": oid, "amount_vnd": amt, "reason": reason_en},
        })

    if domain == "ecommerce" and lang == "en":
        person = _pick(_EN_PEOPLE, idx, 5, 3)
        if variant == 0:
            sku = f"ITEM-{210 + idx * 9}"
            price = round(19.99 + (idx % 8) * 7.5, 2)
            text = (
                f"Update catalog price of {sku} to ${price} USD effective immediately."
                if phrasing == 0 else
                f"Set the retail price for product {sku} to {price} USD as approved by {person}."
                if phrasing == 1 else
                f"Adjust storefront listing {sku} so its unit price becomes ${price} USD."
                if phrasing == 2 else
                f"Merchandising manager {person} asked to reprice SKU {sku} at {price} USD."
            )
            tools = _tool_def("update_catalog_price", "Update product price", {
                "sku": {"type": "string"}, "price_usd": {"type": "number"},
            })
            return _make_tool_seed(seed_id, domain, lang, text, tools, {
                "name": "update_catalog_price", "arguments": {"sku": sku, "price_usd": price},
            })
        code = f"FLASH{15 + idx % 20}"
        pct = 10 + (idx % 4) * 5
        text = (
            f"Create flash promo code {code} for {pct}% discount expiring on {date_iso}."
            if phrasing == 0 else
            f"Publish discount voucher {code} offering {pct}% off through {date_iso} for {person}'s campaign."
            if phrasing == 1 else
            f"Activate promotional coupon {code} giving {pct}% savings until {date_iso}."
            if phrasing == 2 else
            f"Generate checkout code {code} with a {pct}% markdown valid up to {date_iso}."
        )
        tools = _tool_def("publish_promo_code", "Create promotional code", {
            "code": {"type": "string"}, "discount_pct": {"type": "integer"}, "expires_at": {"type": "string"},
        })
        return _make_tool_seed(seed_id, domain, lang, text, tools, {
            "name": "publish_promo_code", "arguments": {"code": code, "discount_pct": pct, "expires_at": date_iso},
        })

    if domain == "fintech" and lang == "vi":
        person = _pick(_VI_PEOPLE, idx, 7, 4)
        if variant == 0:
            acc = f"TK-{9000 + idx * 19}"
            limit_vnd = (1 + idx % 5) * 20000000
            text = (
                f"Điều chỉnh hạn mức chuyển khoản ngày của tài khoản {acc} lên {limit_vnd} VND cho khách {person}."
                if phrasing == 0 else
                f"Nâng giới hạn giao dịch mỗi ngày cho {person} (số tài khoản {acc}) thành {limit_vnd} VND."
            )
            tools = _tool_def("set_daily_transfer_limit", "Đặt hạn mức chuyển khoản ngày", {
                "account_id": {"type": "string"}, "holder_name": {"type": "string"}, "limit_vnd": {"type": "integer"},
            })
            return _make_tool_seed(seed_id, domain, lang, text, tools, {
                "name": "set_daily_transfer_limit",
                "arguments": {"account_id": acc, "holder_name": person, "limit_vnd": limit_vnd},
            })
        card = f"CRD-{310 + idx * 11}"
        text = (
            f"Tạm khóa thẻ tín dụng {card} của {person} do phát hiện giao dịch bất thường."
            if phrasing == 0 else
            f"Đóng băng khẩn cấp thẻ {card} thuộc {person} vì cảnh báo gian lận."
        )
        tools = _tool_def("freeze_card", "Tạm khóa thẻ thanh toán", {
            "card_id": {"type": "string"}, "holder_name": {"type": "string"}, "reason": {"type": "string"},
        })
        return _make_tool_seed(seed_id, domain, lang, text, tools, {
            "name": "freeze_card",
            "arguments": {"card_id": card, "holder_name": person, "reason": "suspicious transaction"},
        })

    if domain == "fintech" and lang == "en":
        company = _pick(_EN_COMPANIES, idx, 5, 2)
        if variant == 0:
            acct = f"ACCT-{4200 + idx * 13}"
            text = (
                f"Export monthly ledger CSV for account {acct} ({company}) covering {date_iso[:7]}."
                if phrasing == 0 else
                f"Generate the {date_iso[:7]} CSV statement for merchant {company} under {acct}."
            )
            tools = _tool_def("export_ledger_csv", "Export monthly ledger statement", {
                "account_id": {"type": "string"}, "merchant": {"type": "string"}, "month": {"type": "string"},
            })
            return _make_tool_seed(seed_id, domain, lang, text, tools, {
                "name": "export_ledger_csv",
                "arguments": {"account_id": acct, "merchant": company, "month": date_iso[:7]},
            })
        tx = f"TX-{7700 + idx * 29}"
        text = (
            f"Mark flagged wire {tx} for {company} as approved after manual compliance review."
            if phrasing == 0 else
            f"Approve held transaction {tx} belonging to {company} following compliance check."
        )
        tools = _tool_def("resolve_compliance_hold", "Approve or reject held transaction", {
            "tx_id": {"type": "string"}, "merchant": {"type": "string"},
            "decision": {"type": "string", "enum": ["approve", "reject"]},
        })
        return _make_tool_seed(seed_id, domain, lang, text, tools, {
            "name": "resolve_compliance_hold",
            "arguments": {"tx_id": tx, "merchant": company, "decision": "approve"},
        })

    if domain == "it_sre" and lang == "vi":
        services = ("gateway-worker", "vllm-runner", "sqlite-wal-sync", "auth-verifier", "model-router-edge", "kv-telemetry-sink")
        svc = _pick(services, idx, 5, 1)
        person = _pick(_VI_PEOPLE, idx, 7, 1)
        if variant == 0:
            mins = 30 + (idx % 4) * 15
            maint_reasons = (
                ("bảo trì định kỳ cụm máy chủ", "scheduled cluster maintenance"),
                ("nâng cấp chứng chỉ TLS nội bộ", "internal TLS certificate renewal"),
                ("khởi động lại node lưu trữ", "storage node restart"),
                ("di chuyển phân vùng cơ sở dữ liệu", "database shard migration"),
            )
            m_vi, m_en = _pick(maint_reasons, idx, 1, 0)
            text = (
                f"Tạm tắt cảnh báo dịch vụ {svc} trong {mins} phút để {m_vi} ({person} phụ trách)."
                if phrasing == 0 else
                f"Kỹ sư {person} yêu cầu đặt chế độ im lặng cảnh báo cho {svc} kéo dài {mins} phút phục vụ {m_vi}."
                if phrasing == 1 else
                f"Ngưng gửi thông báo Pager cho cụm {svc} suốt {mins} phút trong lúc {m_vi}."
                if phrasing == 2 else
                f"Tạm hoãn chuông cảnh báo của {svc} khoảng {mins} phút để {person} thực hiện {m_vi}."
            )
            tools = _tool_def("silence_alert", "Tạm tắt cảnh báo giám sát", {
                "service": {"type": "string"}, "duration_minutes": {"type": "integer"}, "reason": {"type": "string"},
            })
            return _make_tool_seed(seed_id, domain, lang, text, tools, {
                "name": "silence_alert",
                "arguments": {"service": svc, "duration_minutes": mins, "reason": m_en},
            })
        ver = f"v1.{4 + idx % 5}.{idx % 8}"
        text = (
            f"Khôi phục dịch vụ {svc} về phiên bản ổn định {ver} tại cụm sản xuất."
            if phrasing == 0 else
            f"Thực hiện rollback {svc} xuống bản phát hành {ver} trên môi trường production theo lệnh của {person}."
            if phrasing == 1 else
            f"Đưa microservice {svc} quay lại tag {ver} ở tầng production ngay lập tức."
            if phrasing == 2 else
            f"{person} xác nhận cần hạ cấp production của {svc} về bản {ver} để xử lý lỗi bộ nhớ."
        )
        tools = _tool_def("rollback_deployment", "Quay lui phiên bản dịch vụ", {
            "service": {"type": "string"}, "target_version": {"type": "string"},
            "environment": {"type": "string", "enum": ["staging", "production"]},
        })
        return _make_tool_seed(seed_id, domain, lang, text, tools, {
            "name": "rollback_deployment",
            "arguments": {"service": svc, "target_version": ver, "environment": "production"},
        })

    if domain == "it_sre" and lang == "en":
        services = ("inference-edge", "kv-router", "billing-cron", "schema-validator", "audit-collector", "token-limiter")
        svc = _pick(services, idx, 5, 2)
        person = _pick(_EN_PEOPLE, idx, 7, 1)
        if variant == 0:
            ttl = 60 + (idx % 5) * 30
            text = (
                f"Purge edge cache keys with prefix '/v1/models/{svc}' and reset TTL to {ttl} seconds."
                if phrasing == 0 else
                f"Invalidate cache namespace '/v1/models/{svc}' and apply a {ttl}s TTL per {person}."
                if phrasing == 1 else
                f"Flush CDN entries matching '/v1/models/{svc}' and configure a {ttl}-second expiration."
                if phrasing == 2 else
                f"On-call engineer {person} requested clearing '/v1/models/{svc}' cache keys with {ttl}s TTL."
            )
            tools = _tool_def("purge_edge_cache", "Invalidate cache keys by prefix", {
                "prefix": {"type": "string"}, "ttl_seconds": {"type": "integer"},
            })
            return _make_tool_seed(seed_id, domain, lang, text, tools, {
                "name": "purge_edge_cache",
                "arguments": {"prefix": f"/v1/models/{svc}", "ttl_seconds": ttl},
            })
        replicas = 2 + idx % 5
        reg = ("us-east-1", "eu-west-1", "ap-southeast-1")[idx % 3]
        text = (
            f"Scale {svc} in {reg} to {replicas} active workers."
            if phrasing == 0 else
            f"Set worker replica count for {svc} ({reg}) to {replicas} at {person}'s request."
            if phrasing == 1 else
            f"Resize the {svc} pool inside {reg} so {replicas} containers stay warm."
            if phrasing == 2 else
            f"SRE {person} asked to adjust {svc} capacity in {reg} up to {replicas} replicas."
        )
        tools = _tool_def("scale_workers", "Scale worker instances", {
            "service": {"type": "string"}, "region": {"type": "string"}, "replicas": {"type": "integer"},
        })
        return _make_tool_seed(seed_id, domain, lang, text, tools, {
            "name": "scale_workers", "arguments": {"service": svc, "region": reg, "replicas": replicas},
        })

    if domain == "booking" and lang == "vi":
        person = _pick(_VI_PEOPLE, idx, 5, 6)
        city = _pick(_VI_CITIES, idx, 3, 1).split(",")[0]
        if variant == 0:
            rooms = 1 + idx % 3
            text = (
                f"Đặt {rooms} phòng khách sạn tại {city} cho khách {person} nhận phòng ngày {date_vn}."
                if phrasing == 0 else
                f"Giữ {rooms} phòng ở {city} dưới tên {person} bắt đầu từ {date_vn}."
            )
            tools = _tool_def("reserve_hotel_rooms", "Đặt phòng khách sạn", {
                "guest_name": {"type": "string"}, "city": {"type": "string"},
                "rooms": {"type": "integer"}, "checkin_date": {"type": "string"},
            })
            return _make_tool_seed(seed_id, domain, lang, text, tools, {
                "name": "reserve_hotel_rooms",
                "arguments": {"guest_name": person, "city": city, "rooms": rooms, "checkin_date": date_iso},
            })
        res = f"BK-{820 + idx * 9}"
        text = (
            f"Hủy mã đặt chỗ {res} tại {city} theo yêu cầu của {person}."
            if phrasing == 0 else
            f"Xác nhận hủy bỏ lịch đặt {res} ở {city} cho khách hàng {person}."
        )
        tools = _tool_def("cancel_reservation", "Hủy đặt chỗ", {
            "reservation_id": {"type": "string"}, "guest_name": {"type": "string"},
        })
        return _make_tool_seed(seed_id, domain, lang, text, tools, {
            "name": "cancel_reservation", "arguments": {"reservation_id": res, "guest_name": person},
        })

    if domain == "booking" and lang == "en":
        person = _pick(_EN_PEOPLE, idx, 5, 6)
        city = _pick(_EN_CITIES, idx, 3, 1)
        if variant == 0:
            seats = 2 + idx % 6
            text = (
                f"Book a table for {seats} guests under {person} in {city} at 19:30 on {date_iso}."
                if phrasing == 0 else
                f"Reserve dinner seating for {seats} for {person} ({city}) on {date_iso} at 19:30."
            )
            tools = _tool_def("book_restaurant_table", "Reserve restaurant seating", {
                "guest_name": {"type": "string"}, "city": {"type": "string"},
                "party_size": {"type": "integer"}, "date": {"type": "string"}, "time": {"type": "string"},
            })
            return _make_tool_seed(seed_id, domain, lang, text, tools, {
                "name": "book_restaurant_table",
                "arguments": {"guest_name": person, "city": city, "party_size": seats, "date": date_iso, "time": "19:30"},
            })
        res = f"RES-{910 + idx * 7}"
        text = (
            f"Reschedule reservation {res} for {person} to new date {date_iso}."
            if phrasing == 0 else
            f"Move booking {res} belonging to {person} to {date_iso}."
        )
        tools = _tool_def("reschedule_booking", "Change reservation date", {
            "booking_id": {"type": "string"}, "guest_name": {"type": "string"}, "new_date": {"type": "string"},
        })
        return _make_tool_seed(seed_id, domain, lang, text, tools, {
            "name": "reschedule_booking", "arguments": {"booking_id": res, "guest_name": person, "new_date": date_iso},
        })

    if domain == "hr" and lang == "vi":
        person = _pick(_VI_PEOPLE, idx, 11, 3)
        if variant == 0:
            emp = f"NV-{600 + idx * 7}"
            days = 1 + idx % 4
            text = (
                f"Phê duyệt đơn nghỉ phép {days} ngày từ {date_vn} cho nhân viên {person} (mã {emp})."
                if phrasing == 0 else
                f"Duyệt phép {days} ngày bắt đầu {date_vn} của {person}, mã nhân sự {emp}."
            )
            tools = _tool_def("approve_leave_request", "Phê duyệt nghỉ phép", {
                "employee_id": {"type": "string"}, "employee_name": {"type": "string"},
                "days": {"type": "integer"}, "start_date": {"type": "string"},
            })
            return _make_tool_seed(seed_id, domain, lang, text, tools, {
                "name": "approve_leave_request",
                "arguments": {"employee_id": emp, "employee_name": person, "days": days, "start_date": date_iso},
            })
        role = ("Kỹ sư Rust", "Chuyên viên Kiểm thử", "Quản lý Sản phẩm")[idx % 3]
        text = (
            f"Gửi thư mời nhận việc vị trí {role} cho ứng viên {person} bắt đầu làm từ {date_vn}."
            if phrasing == 0 else
            f"Phát hành offer chính thức chức danh {role} tới {person}, ngày nhận việc {date_vn}."
        )
        tools = _tool_def("send_offer_letter", "Gửi thư mời nhận việc", {
            "candidate_name": {"type": "string"}, "role": {"type": "string"}, "start_date": {"type": "string"},
        })
        return _make_tool_seed(seed_id, domain, lang, text, tools, {
            "name": "send_offer_letter",
            "arguments": {"candidate_name": person, "role": role, "start_date": date_iso},
        })

    if domain == "hr" and lang == "en":
        person = _pick(_EN_PEOPLE, idx, 11, 3)
        if variant == 0:
            emp = f"EMP-{510 + idx * 9}"
            dept = ("Platform", "Security", "Finance")[idx % 3]
            text = (
                f"Grant read-only staging VPN access to {person} ({emp}) in {dept} department."
                if phrasing == 0 else
                f"Provision staging VPN credentials for {dept} team member {person} (ID {emp})."
            )
            tools = _tool_def("provision_vpn_access", "Grant VPN role access", {
                "employee_id": {"type": "string"}, "employee_name": {"type": "string"},
                "department": {"type": "string"}, "tier": {"type": "string", "enum": ["staging", "prod"]},
            })
            return _make_tool_seed(seed_id, domain, lang, text, tools, {
                "name": "provision_vpn_access",
                "arguments": {"employee_id": emp, "employee_name": person, "department": dept, "tier": "staging"},
            })
        cand = f"CND-{310 + idx * 13}"
        text = (
            f"Schedule a 45-minute technical interview with {person} (ID {cand}) on {date_iso}."
            if phrasing == 0 else
            f"Book a 45 min engineering panel for candidate {person} ({cand}) on {date_iso}."
        )
        tools = _tool_def("schedule_interview", "Book candidate interview", {
            "candidate_id": {"type": "string"}, "candidate_name": {"type": "string"},
            "date": {"type": "string"}, "duration_min": {"type": "integer"},
        })
        return _make_tool_seed(seed_id, domain, lang, text, tools, {
            "name": "schedule_interview",
            "arguments": {"candidate_id": cand, "candidate_name": person, "date": date_iso, "duration_min": 45},
        })

    if domain == "customer_support" and lang == "vi":
        person = _pick(_VI_PEOPLE, idx, 7, 5)
        if variant == 0:
            tk = f"CS-{1100 + idx * 11}"
            text = (
                f"Chuyển phiếu hỗ trợ {tk} của khách {person} lên nhóm kỹ thuật cấp 2 với mức ưu tiên cao."
                if phrasing == 0 else
                f"Leo thang ticket {tk} ({person}) sang tier 2 kỹ thuật ở trạng thái khẩn cấp."
            )
            tools = _tool_def("escalate_support_ticket", "Chuyển cấp phiếu hỗ trợ", {
                "ticket_id": {"type": "string"}, "customer": {"type": "string"},
                "target_tier": {"type": "string", "enum": ["tier_1", "tier_2", "tier_3"]},
                "priority": {"type": "string", "enum": ["normal", "high"]},
            })
            return _make_tool_seed(seed_id, domain, lang, text, tools, {
                "name": "escalate_support_ticket",
                "arguments": {"ticket_id": tk, "customer": person, "target_tier": "tier_2", "priority": "high"},
            })
        uid = f"USR-{410 + idx * 7}"
        text = (
            f"Gửi liên kết đặt lại mật khẩu qua email cho người dùng {uid} ({person})."
            if phrasing == 0 else
            f"Kích hoạt email khôi phục mật khẩu tới tài khoản {uid} của khách {person}."
        )
        tools = _tool_def("send_password_reset", "Gửi liên kết đặt lại mật khẩu", {
            "user_id": {"type": "string"}, "customer": {"type": "string"},
            "channel": {"type": "string", "enum": ["email", "sms"]},
        })
        return _make_tool_seed(seed_id, domain, lang, text, tools, {
            "name": "send_password_reset",
            "arguments": {"user_id": uid, "customer": person, "channel": "email"},
        })

    # customer_support + en
    person = _pick(_EN_PEOPLE, idx, 7, 5)
    company = _pick(_EN_COMPANIES, idx, 3, 2)
    if variant == 0:
        tk = f"TCK-{6200 + idx * 13}"
        credit = 25 + (idx % 6) * 15
        text = (
            f"Apply a ${credit} SLA service credit to {company} for ticket {tk} reported by {person}."
            if phrasing == 0 else
            f"Issue ${credit} USD account credit to {company} (contact {person}) referencing case {tk}."
        )
        tools = _tool_def("apply_sla_credit", "Credit customer billing account", {
            "ticket_id": {"type": "string"}, "company": {"type": "string"},
            "contact": {"type": "string"}, "credit_usd": {"type": "integer"},
        })
        return _make_tool_seed(seed_id, domain, lang, text, tools, {
            "name": "apply_sla_credit",
            "arguments": {"ticket_id": tk, "company": company, "contact": person, "credit_usd": credit},
        })
    kb_topics = ("webhook signature rotation", "custom domain TLS setup", "tenant quota increase", "SSO group mapping")
    topic = _pick(kb_topics, idx, 3, 0)
    text = (
        f"Search the support knowledge base for 3 articles on '{topic}' requested by {person}."
        if phrasing == 0 else
        f"Fetch the top 3 documentation guides about {topic} for customer {person}."
    )
    tools = _tool_def("search_help_docs", "Search support documentation", {
        "query": {"type": "string"}, "top_k": {"type": "integer"},
    })
    return _make_tool_seed(seed_id, domain, lang, text, tools, {
        "name": "search_help_docs", "arguments": {"query": topic, "top_k": 3},
    })


# ---------------------------------------------------------------------------
# Abstention builders (json_extract abstain + tool_call abstain)
# ---------------------------------------------------------------------------

_VI_ABS_TOPICS = (
    ("logistics", "Chuyến xe xuất phát lúc bình minh nhưng tài xế chỉ nhắn rằng trời mưa lớn, chưa báo biển số xe hay tổng khối lượng hàng.", ("plate_number", "weight_kg")),
    ("logistics", "Kho trung chuyển thông báo đã tiếp nhận bưu kiện nhỏ nhưng tem nhãn bị mờ hoàn toàn nên không đọc được mã vận đơn và tỉnh nhận.", ("waybill_id", "province")),
    ("logistics", "Đội giao nhận vừa chụp ảnh bãi đỗ xe trống sau ca trực chiều, hoàn toàn không đính kèm số hiệu container hay tên người nhận.", ("container_id", "recipient")),
    ("logistics", "Email phản hồi từ bến cảng chỉ thông báo lịch nghỉ lễ quốc khánh và không đề cập phí lưu bãi hay ngày tàu cập bến.", ("demurrage_vnd", "arrival_date")),
    ("ecommerce", "Khách hàng để lại bình luận khen màu sắc sản phẩm rất tinh tế và hỏi tuần sau cửa hàng có mở thêm chi nhánh mới không.", ("order_id", "total_vnd")),
    ("ecommerce", "Người mua nhắn tin hỏi cách vệ sinh ấm pha trà gốm sứ nhưng chưa cung cấp mã đơn hàng hay số điện thoại đặt mua.", ("order_id", "phone_number")),
    ("ecommerce", "Bài đăng giới thiệu bộ sưu tập mùa thu chỉ nêu cảm hứng thiết kế và chưa công bố mã SKU hay giá niêm yết.", ("sku", "price_vnd")),
    ("ecommerce", "Tin nhắn hỏi thăm cửa hàng ở trung tâm thương mại có giữ xe miễn phí không, không có tên sản phẩm hay số lượng.", ("product_name", "quantity")),
    ("fintech", "Bản tin nội bộ buổi sáng chỉ nhắc lịch bảo trì cổng thanh toán vào cuối tuần, không có số tài khoản hay giá trị giao dịch nào.", ("account_id", "amount_vnd")),
    ("fintech", "Nhân viên kế toán gửi email nhắc họp tổng kết quý nhưng quên đính kèm mã hóa đơn và số tiền thuế giá trị gia tăng.", ("invoice_id", "vat_vnd")),
    ("fintech", "Khách gọi tổng đài hỏi quy trình mở sổ tiết kiệm trực tuyến nói chung, chưa cung cấp số căn cước hay kỳ hạn gửi.", ("id_number", "term_months")),
    ("fintech", "Thư thông báo nâng cấp ứng dụng ngân hàng di động chỉ giới thiệu giao diện mới, thiếu mã giao dịch và phí chuyển khoản.", ("tx_id", "fee_vnd")),
    ("it_sre", "Ghi chú bàn giao ca đêm viết ngắn gọn rằng hệ thống chạy bình thường và không nêu tên dịch vụ hay chỉ số độ trễ cụ thể.", ("service", "p99_ms")),
    ("it_sre", "Tin nhắn trong nhóm kỹ thuật chỉ hỏi mọi người đã ăn trưa chưa, hoàn toàn không chứa thông tin mã lỗi hay tên cụm máy chủ.", ("error_code", "cluster_name")),
    ("it_sre", "Biên bản thảo luận kiến trúc tuần tới bàn về việc dọn dẹp tài liệu nội bộ, không ghi mã sự cố hay tỷ lệ lỗi API.", ("incident_id", "error_rate_pct")),
    ("it_sre", "Ghi chú cá nhân của trực ban nhắc mọi người kiểm tra chìa khóa tủ rack và không có số liệu CPU hay vùng triển khai.", ("cpu_pct", "region")),
    ("booking", "Du khách gọi điện hỏi mùa nào ở vùng núi phía Bắc có hoa mận nở đẹp nhất nhưng chưa chốt ngày đi hay số lượng phòng.", ("checkin_date", "room_count")),
    ("booking", "Thư trả lời tự động của khu nghỉ dưỡng cảm ơn quý khách đã quan tâm và chưa xác nhận mã đặt phòng hay giá tiền.", ("booking_id", "total_vnd")),
    ("booking", "Tin nhắn hỏi nhà hàng có phục vụ món chay vào buổi trưa không nhưng không nêu tên khách đặt hay số lượng người.", ("guest_name", "party_size")),
    ("booking", "Thông báo bảo trì hồ bơi của khách sạn trong buổi sáng thứ Tư, không kèm mã đặt chỗ hay ngày nhận phòng của khách.", ("reservation_id", "checkin_date")),
    ("hr", "Thông báo từ ban tổ chức mời toàn thể nhân viên tham dự tiệc cuối năm tại sảnh chính, không ghi mã nhân viên hay số ngày nghỉ phép.", ("employee_id", "leave_days")),
    ("hr", "Ứng viên gửi lời cảm ơn sau buổi trò chuyện làm quen và chưa đính kèm số năm kinh nghiệm hay mức lương mong muốn.", ("years_exp", "expected_salary_vnd")),
    ("hr", "Bản tin văn hóa doanh nghiệp chia sẻ ảnh chạy bộ cuối tuần của công ty, thiếu mã tuyển dụng và tên bộ phận.", ("req_id", "department")),
    ("hr", "Nhắc nhở từ phòng hành chính về việc tắt đèn khi rời văn phòng, không chứa tên nhân sự hay đánh giá KPI.", ("employee_name", "kpi_score")),
    ("customer_support", "Khách hàng gửi tin nhắn chỉ nói 'Cảm ơn đội ngũ đã phản hồi nhanh nhé' mà không nêu mã phiếu hay mô tả lỗi kỹ thuật.", ("ticket_id", "issue_summary")),
    ("customer_support", "Cuộc gọi nhỡ từ số lạ kéo dài hai giây rồi ngắt máy, tổng đài chưa ghi nhận được tên người gọi hay nội dung cần hỗ trợ.", ("caller_name", "request_detail")),
    ("customer_support", "Phản hồi chung khen giao diện trang web dễ nhìn mà không đề cập tên công ty hay mã ca hỗ trợ.", ("company", "case_id")),
    ("customer_support", "Khách hỏi giờ làm việc ngày thứ Bảy của trung tâm bảo hành, không đính kèm số seri thiết bị hay mô tả sự cố.", ("serial_number", "issue")),
)

_EN_ABS_TOPICS = (
    ("logistics", "The depot supervisor only wrote that the afternoon storm slowed dock loading, omitting any container number or total tonnage.", ("container_id", "weight_tons")),
    ("logistics", "A handwritten pallet tag was smudged in transit so neither the carrier name nor the destination postal code can be read.", ("carrier", "postal_code")),
    ("logistics", "Warehouse shift note mentioning new forklift batteries arrived this morning, without a waybill code or freight weight.", ("waybill_id", "weight_kg")),
    ("logistics", "Port bulletin announcing adjusted gate hours during the regional holiday, containing no vessel name or customs entry ID.", ("vessel_name", "declaration_id")),
    ("ecommerce", "Shopper message: 'Do you carry this canvas tote in olive green, and is the strap machine washable?' No order or price mentioned.", ("order_id", "price_usd")),
    ("ecommerce", "Newsletter blurb announcing seasonal gift guides arriving next month, with zero SKU codes or discount percentages listed.", ("sku", "discount_pct")),
    ("ecommerce", "Product Q&A asking whether the ceramic mug fits standard cup holders; neither customer name nor quantity appears.", ("customer", "quantity")),
    ("ecommerce", "Store banner praising eco-friendly cardboard mailers without mentioning an RMA ticket or refund total.", ("rma_id", "refund_usd")),
    ("fintech", "Morning team standup note reminding analysts about Friday compliance training; no wire ID or settlement currency appears.", ("wire_id", "currency")),
    ("fintech", "Client email asking about general branch holiday hours without specifying an account number or requested transfer limit.", ("account_id", "limit_usd")),
    ("fintech", "Quarterly newsletter summarizing macro interest rate trends, containing zero card digits or fraud alert IDs.", ("alert_id", "card_last4")),
    ("fintech", "Compliance reminder about annual password rotation policy; no merchant statement ID or payout figure is present.", ("statement_id", "net_usd")),
    ("it_sre", "Shift handoff note: 'Everything looked quiet overnight, feel free to grab coffee.' No service name or latency figure provided.", ("service", "p99_ms")),
    ("it_sre", "Chat snippet: 'Can someone review my doc before tomorrow?' Contains no incident ticket ID or affected cloud region.", ("incident_id", "region")),
    ("it_sre", "Calendar invite for the quarterly infrastructure retrospective without any release tag or error budget percentage.", ("release_id", "error_budget_pct")),
    ("it_sre", "Wiki page explaining how to request a staging badge, omitting cluster CPU load and memory consumption.", ("cpu_pct", "memory_gb")),
    ("booking", "Traveler inquiry asking whether coastal ferries usually run in late October, without stating departure city or passenger count.", ("origin", "passengers")),
    ("booking", "Automated welcome message from the venue concierge offering local dining tips; no confirmation code or check-in date exists.", ("confirmation_id", "checkin_date")),
    ("booking", "Visitor question asking if pets are permitted near the courtyard patio, missing guest name and stay duration.", ("guest", "nights")),
    ("booking", "Shuttle brochure highlighting airport pickup signs without listing a flight code or reservation reference.", ("flight_number", "booking_id")),
    ("hr", "Office announcement inviting staff to the Friday town hall and smoothie bar; no candidate name or requisition code is present.", ("candidate_name", "req_id")),
    ("hr", "Thank-you note from a campus visitor praising the workspace tour, with no employee ID or leave duration.", ("employee_id", "leave_days")),
    ("hr", "Facilities memo reminding teams to book desk lockers online, mentioning neither department name nor start date.", ("department", "start_date")),
    ("hr", "Recruiting blog post celebrating engineering interns from last summer; no training hours or certification flag included.", ("hours", "certified")),
    ("customer_support", "Inbound email body: 'Just checking if your support desk is open on Saturdays—thanks!' No case number or error message included.", ("case_id", "error_message")),
    ("customer_support", "Voicemail transcript captured only background music and a brief hang-up, leaving out the company name and issue.", ("company", "issue")),
    ("customer_support", "Community forum post thanking contributors for helpful documentation, without a ticket ID or SLA timer.", ("ticket_id", "first_response_min")),
    ("customer_support", "Short chat reply saying 'Got it, appreciate the update!' missing both contact name and NPS score.", ("contact", "nps_score")),
)

_VI_TOOL_ABS = {
    "logistics": (
        (
            "Hãy đặt xe giao gói hàng này tới miền Trung giúp tôi ngay chiều nay.",
            "Nhờ điều một xe tải đến kho lấy lô hàng vừa đóng gói nhưng mình chưa chốt điểm đi và cân nặng.",
            "Gửi gấp kiện hàng mới giúp anh nhé, địa chỉ cụ thể lát nữa anh nhắn sau.",
        ),
        "schedule_pickup", "Đặt lịch xe lấy hàng", {"origin": {"type": "string"}, "destination": {"type": "string"}, "weight_kg": {"type": "number"}},
    ),
    "ecommerce": (
        (
            "Hoàn tiền cho đơn hàng vừa rồi của khách giúp mình nhé.",
            "Khách mới gọi phàn nàn, em xử lý trả lại tiền đơn cũ giúp chị mà chưa rõ mã đơn nào.",
            "Tạo lệnh hoàn phí cho giao dịch mua sắm sáng nay giùm bộ phận kế toán.",
        ),
        "issue_order_refund", "Hoàn tiền đơn hàng", {"order_id": {"type": "string"}, "amount_vnd": {"type": "integer"}},
    ),
    "fintech": (
        (
            "Chuyển ngay một khoản tiền sang tài khoản đối tác bên kia giùm tôi.",
            "Nhờ hệ thống giải ngân thanh toán hợp đồng cho nhà cung cấp mà chưa có số tài khoản nhận.",
            "Thực hiện chuyển khoản nội bộ giúp anh trong hôm nay nhé, số tiền anh sẽ báo lại.",
        ),
        "transfer_funds", "Chuyển khoản ngân hàng", {"from_account": {"type": "string"}, "to_account": {"type": "string"}, "amount_vnd": {"type": "integer"}},
    ),
    "it_sre": (
        (
            "Khởi động lại dịch vụ đang chậm ở cụm máy chủ ngoài kia giúp mình.",
            "Có vẻ một container bị treo nhẹ, em restart giúp anh nhưng chưa xác định tên service.",
            "Hãy khởi động lại tiến trình xử lý vừa báo đỏ trên màn hình theo dõi.",
        ),
        "restart_service", "Khởi động lại dịch vụ", {"service": {"type": "string"}, "region": {"type": "string"}},
    ),
    "booking": (
        (
            "Đặt giúp tôi vé tàu đi nghỉ mát cuối tuần tới nhé.",
            "Tìm và giữ chỗ tàu hỏa cho chuyến du lịch gia đình tháng sau giúp mình.",
            "Mua giúp hai vé tàu khứ hồi cho sếp đi công tác nhưng chưa có ngày khởi hành và ga đến.",
        ),
        "book_train_ticket", "Đặt vé tàu hỏa", {"origin": {"type": "string"}, "destination": {"type": "string"}, "travel_date": {"type": "string"}},
    ),
    "hr": (
        (
            "Duyệt giúp đơn xin nghỉ phép sắp tới của bạn nhân viên mới đó.",
            "Xác nhận cho phép bạn kỹ sư phòng dữ liệu nghỉ vài hôm tuần tới giùm chị.",
            "Chấp thuận yêu cầu nghỉ phép năm vừa gửi lên hệ thống mà chưa rõ mã nhân sự.",
        ),
        "approve_leave", "Phê duyệt nghỉ phép", {"employee_id": {"type": "string"}, "days": {"type": "integer"}},
    ),
    "customer_support": (
        (
            "Đóng phiếu hỗ trợ vừa trao đổi ban nãy lại giúp tôi nhé.",
            "Khách nói đã tự khắc phục được rồi, em đóng ticket đó lại giùm anh.",
            "Đánh dấu hoàn tất yêu cầu hỗ trợ hôm qua mà mình quên ghi lại mã phiếu.",
        ),
        "close_ticket", "Đóng phiếu hỗ trợ", {"ticket_id": {"type": "string"}, "resolution": {"type": "string"}},
    ),
}

_EN_TOOL_ABS = {
    "logistics": (
        (
            "Dispatch a courier truck for that pallet sitting near the west gate right away.",
            "Send a pickup driver to collect the urgent shipment even though we don't have the waybill yet.",
            "Schedule freight pickup for the crates downstairs whenever someone is free.",
        ),
        "dispatch_courier", "Dispatch pickup truck", {"facility": {"type": "string"}, "waybill_id": {"type": "string"}, "weight_kg": {"type": "number"}},
    ),
    "ecommerce": (
        (
            "Apply a promotional discount to that shopper's cart before checkout.",
            "Attach our seasonal voucher to the customer's open basket without a cart ID.",
            "Give the buyer a coupon markdown before they finish paying today.",
        ),
        "apply_cart_promo", "Apply promo code to cart", {"cart_id": {"type": "string"}, "promo_code": {"type": "string"}},
    ),
    "fintech": (
        (
            "Issue a partial wire refund for the disputed enterprise charge.",
            "Send back part of that merchant's settled transfer once finance confirms the amount.",
            "Reimburse the client wire from Tuesday morning, exact USD amount TBD.",
        ),
        "issue_wire_refund", "Refund settled wire", {"wire_id": {"type": "string"}, "amount_usd": {"type": "number"}},
    ),
    "it_sre": (
        (
            "Scale down the noisy background worker deployment right now.",
            "Trim worker replicas in one of the production regions to save compute.",
            "Reduce container count for the queue processor we talked about during standup.",
        ),
        "scale_deployment", "Adjust worker replicas", {"service": {"type": "string"}, "region": {"type": "string"}, "replicas": {"type": "integer"}},
    ),
    "booking": (
        (
            "Reserve a meeting room for the product sync sometime next Thursday.",
            "Grab a conference space in the main office for our team workshop next week.",
            "Book a quiet room for the afternoon design review once we know headcount.",
        ),
        "reserve_room", "Reserve conference room", {"building": {"type": "string"}, "date": {"type": "string"}, "seats": {"type": "integer"}},
    ),
    "hr": (
        (
            "Send an onboarding laptop order for the incoming analyst starting soon.",
            "Provision a new workstation for our next engineering hire before orientation.",
            "Order hardware for the candidate joining the finance team next month.",
        ),
        "order_laptop", "Order new hire hardware", {"employee_name": {"type": "string"}, "model": {"type": "string"}, "ship_to": {"type": "string"}},
    ),
    "customer_support": (
        (
            "Escalate that customer's billing complaint to tier 2 engineering.",
            "Route the urgent outage ticket from earlier today up to senior support.",
            "Bump this client's open helpdesk thread to a higher support tier.",
        ),
        "escalate_case", "Escalate support ticket", {"case_id": {"type": "string"}, "tier": {"type": "string"}},
    ),
}


def _build_abstain_seed(domain: str, lang: str, idx: int, seed_id: str, *, as_tool: bool) -> dict[str, Any]:
    if as_tool:
        prompts, fn_name, desc, props = (_VI_TOOL_ABS if lang == "vi" else _EN_TOOL_ABS)[domain]
        text = prompts[idx % len(prompts)]
        if idx >= len(prompts):
            suffix = f" [Mã tham chiếu nội bộ {idx + 1}]" if lang == "vi" else f" [Internal ref {idx + 1}]"
            text = f"{text}{suffix}"
        tools = _tool_def(fn_name, desc, props)
        return _make_tool_seed(seed_id, domain, lang, text, tools, None, should_abstain=True)

    pool = [item for item in (_VI_ABS_TOPICS if lang == "vi" else _EN_ABS_TOPICS) if item[0] == domain]
    _, base_text, fields = pool[idx % len(pool)]
    if idx >= len(pool):
        suffix = f" [Ghi nhận nội bộ #{idx + 1}]" if lang == "vi" else f" [Internal memo #{idx + 1}]"
        user_text = f"{base_text}{suffix}"
    else:
        user_text = base_text

    props: dict[str, Any] = {}
    exp: dict[str, Any] = {"abstain": True, "missing_fields": list(fields)}
    for f in fields:
        if f.endswith("_count") or f in {"days", "latency_ms", "tenure_days"}:
            ftype = ["integer", "null"]
        elif any(tok in f for tok in ("_kg", "_vnd", "_usd", "_pct", "_tons", "amount", "budget", "salary", "price", "fee")):
            ftype = ["number", "null"]
        else:
            ftype = ["string", "null"]
        props[f] = {"type": ftype}
        exp[f] = None
    props["abstain"] = {"type": "boolean"}
    props["missing_fields"] = {"type": "array", "items": {"type": "string"}}
    schema = _schema_obj(props, ["abstain", "missing_fields"])
    return _make_json_seed(seed_id, domain, lang, user_text, schema, exp, should_abstain=True)


def generate_bilingual_seeds(count: int = 360) -> list[dict[str, Any]]:
    """Generate ``count`` deterministic, diverse VN/EN seeds across 7 domains.

    Task mix: ``~55%`` non-abstain ``json_extract``, ``~30%`` non-abstain ``tool_call``,
    and ``~15%`` ``should_abstain=True`` (split between ``json_extract`` and ``tool_call``).
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"count must be a positive integer, got {count!r}")

    n_abstain = round(count * 0.15)
    n_tool = round(count * 0.30)
    if n_abstain + n_tool > count:
        n_abstain = max(0, count - n_tool)
    n_json = count - n_abstain - n_tool

    # Build interleaved round-robin slots across (domain, lang) for even coverage.
    buckets = [(d, l) for d in DOMAINS for l in LANGUAGES]
    bucket_counters_json: dict[tuple[str, str], int] = {b: 0 for b in buckets}
    bucket_counters_tool: dict[tuple[str, str], int] = {b: 0 for b in buckets}
    bucket_counters_abs_json: dict[tuple[str, str], int] = {b: 0 for b in buckets}
    bucket_counters_abs_tool: dict[tuple[str, str], int] = {b: 0 for b in buckets}

    # Schedule task kinds in deterministic proportion across the sequence.
    schedule: list[str] = []
    rem_json, rem_tool, rem_abs = n_json, n_tool, n_abstain
    for step in range(count):
        # Pick the category with largest positive deficit vs target ratio.
        total_done = step + 1
        deficits = [
            ("json_extract", (n_json / count) * total_done - (n_json - rem_json) if rem_json > 0 else -1e9),
            ("tool_call", (n_tool / count) * total_done - (n_tool - rem_tool) if rem_tool > 0 else -1e9),
            ("abstain", (n_abstain / count) * total_done - (n_abstain - rem_abs) if rem_abs > 0 else -1e9),
        ]
        chosen_kind = max(deficits, key=lambda x: x[1])[0]
        schedule.append(chosen_kind)
        if chosen_kind == "json_extract":
            rem_json -= 1
        elif chosen_kind == "tool_call":
            rem_tool -= 1
        else:
            rem_abs -= 1

    seeds: list[dict[str, Any]] = []
    abs_seen = 0
    for idx, kind in enumerate(schedule):
        domain, lang = buckets[idx % len(buckets)]
        key = (domain, lang)
        if kind == "json_extract":
            c = bucket_counters_json[key]
            bucket_counters_json[key] = c + 1
            seed_id = f"seed-{domain}-{lang}-json-{idx + 1:04d}"
            seeds.append(_build_json_extract(domain, lang, c, seed_id))
        elif kind == "tool_call":
            c = bucket_counters_tool[key]
            bucket_counters_tool[key] = c + 1
            seed_id = f"seed-{domain}-{lang}-tool-{idx + 1:04d}"
            seeds.append(_build_tool_call(domain, lang, c, seed_id))
        else:
            as_tool = (abs_seen % 3) == 2  # ~2/3 json_extract abstain, ~1/3 tool_call abstain
            abs_seen += 1
            if as_tool:
                c = bucket_counters_abs_tool[key]
                bucket_counters_abs_tool[key] = c + 1
                seed_id = f"seed-{domain}-{lang}-tabs-{idx + 1:04d}"
            else:
                c = bucket_counters_abs_json[key]
                bucket_counters_abs_json[key] = c + 1
                seed_id = f"seed-{domain}-{lang}-jabs-{idx + 1:04d}"
            seeds.append(_build_abstain_seed(domain, lang, c, seed_id, as_tool=as_tool))

    return seeds
