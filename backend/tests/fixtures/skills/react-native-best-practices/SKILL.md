---
name: react-native-best-practices
description: React Native performance and engineering best practices for mobile apps on iOS and Android.
---
# React Native

## Lists
Use FlatList with stable keys, getItemLayout and windowing for long lists.

## Rendering
Memoise expensive components. Avoid inline functions in hot paths.

## Startup
Use Hermes, lazy load screens and keep the JS bundle small.

## Native modules
Keep the bridge traffic low and batch calls.
