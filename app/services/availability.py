from __future__ import annotations

from typing import Any, Dict, List, Optional

from .normalizer import parse_count


_TRUE_TOKENS = {
    '1', 'true', 'yes', 'y', 'available', 'in_stock', 'instock', 'in stock',
    'purchasable', 'publish', 'published', 'موجود', 'قابل خرید', 'قابل_خرید',
}
_FALSE_TOKENS = {
    '0', 'false', 'no', 'n', 'none', 'null', 'nan', 'unavailable', 'out_of_stock',
    'outofstock', 'out of stock', 'not_in_stock', 'not in stock', 'ناموجود', 'تمام شده',
}


def _boolish(value: Any) -> Optional[bool]:
    """Return True/False for common stock flag formats, or None when unknown.

    WooCommerce/Mongo imports often store booleans as strings, integers, Persian text,
    or status values like ``instock``. A plain ``bool('false')`` would be wrong, so all
    availability checks go through this helper.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    token = str(value).strip().lower().replace('-', '_')
    token_space = token.replace('_', ' ')
    if token in _TRUE_TOKENS or token_space in _TRUE_TOKENS:
        return True
    if token in _FALSE_TOKENS or token_space in _FALSE_TOKENS:
        return False
    return None


def _first_present(row: Dict[str, Any], keys: List[str]) -> Any:
    for key in keys:
        if key in row and row.get(key) is not None:
            return row.get(key)
    return None


def is_volume_available(volume: Dict[str, Any]) -> bool:
    stock_flag = _boolish(_first_present(volume, ['is_in_stock', 'in_stock', 'stock_status', 'availability', 'status']))
    purchasable_flag = _boolish(_first_present(volume, ['is_purchasable', 'purchasable', 'can_purchase']))
    stock_qty = parse_count(_first_present(volume, ['stock_quantity', 'quantity', 'qty', 'stock']))

    # Explicit false stock always blocks that volume.
    if stock_flag is False:
        return False
    # Explicit false purchasable blocks that volume.
    if purchasable_flag is False:
        return False
    if stock_qty > 0:
        return True
    if stock_flag is True:
        return True
    return False


def available_volumes(product: Dict[str, Any]) -> List[Dict[str, Any]]:
    volumes = product.get('volumes') or []
    return [v for v in volumes if isinstance(v, dict) and is_volume_available(v)]


def is_product_available(product: Dict[str, Any], min_stock: int = 1) -> bool:
    if not product:
        return False

    stock = parse_count(_first_present(product, ['stock_quantity', 'quantity', 'qty', 'stock']))
    if stock >= min_stock:
        return True

    stock_flag = _boolish(_first_present(product, ['is_in_stock', 'in_stock', 'stock_status', 'availability', 'status']))
    purchasable_flag = _boolish(_first_present(product, ['is_purchasable', 'purchasable', 'can_purchase']))

    if stock_flag is False:
        return False
    if purchasable_flag is False:
        return False
    if stock_flag is True:
        return True

    return len(available_volumes(product)) > 0


def availability_score(product: Dict[str, Any]) -> float:
    if not product:
        return 0.0
    stock = parse_count(_first_present(product, ['stock_quantity', 'quantity', 'qty', 'stock']))
    volume_count = len(available_volumes(product))
    if stock <= 0 and volume_count <= 0:
        stock_flag = _boolish(_first_present(product, ['is_in_stock', 'in_stock', 'stock_status', 'availability', 'status']))
        if stock_flag is not True:
            return 0.0
    return min(1.0, 0.65 + 0.05 * stock + 0.05 * volume_count)
