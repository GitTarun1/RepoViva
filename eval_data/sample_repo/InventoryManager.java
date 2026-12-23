package com.sample.inventory;

import java.util.HashMap;
import java.util.Map;

public class InventoryManager {
    private final Map<String, Integer> stock = new HashMap<>();

    public void restock(String sku, int quantity) {
        if (quantity <= 0) {
            throw new IllegalArgumentException("Restock quantity must be positive");
        }
        int current = stock.getOrDefault(sku, 0);
        stock.put(sku, current + quantity);
    }

    public boolean reserve(String sku, int quantity) {
        int available = stock.getOrDefault(sku, 0);
        if (quantity <= 0 || available < quantity) {
            return false;
        }
        stock.put(sku, available - quantity);
        return true;
    }

    public int getAvailable(String sku) {
        return stock.getOrDefault(sku, 0);
    }
}
