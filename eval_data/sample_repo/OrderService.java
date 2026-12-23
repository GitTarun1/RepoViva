package com.sample.orders;

import java.util.ArrayList;
import java.util.List;

public class OrderService {
    private static final int MAX_ITEMS_PER_ORDER = 25;
    private final List<String> orders = new ArrayList<>();

    public String createOrder(String itemName, int quantity) {
        if (itemName == null || itemName.isBlank()) {
            throw new IllegalArgumentException("Item name is required");
        }
        if (quantity <= 0 || quantity > MAX_ITEMS_PER_ORDER) {
            throw new IllegalArgumentException("Quantity must be between 1 and " + MAX_ITEMS_PER_ORDER);
        }
        String orderId = "ORD-" + (orders.size() + 1);
        orders.add(orderId);
        return orderId;
    }

    public int countOrders() {
        return orders.size();
    }

    public boolean cancelOrder(String orderId) {
        return orders.remove(orderId);
    }
}
