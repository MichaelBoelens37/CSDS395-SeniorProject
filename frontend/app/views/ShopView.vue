<template>
  <Page actionBarHidden="true" class="page-root">
    <GridLayout rows="auto, *">
      <AppHeader row="0" title="Shop" />

      <ScrollView row="1">
        <StackLayout class="screen-content">
          <StackLayout class="shop-hero">
            <Label text="WEAR YOUR PRIVACY" class="shop-eyebrow" />
            <Label
              text="Fabrics made to confuse AI."
              textWrap="true"
              class="shop-title"
            />
            <Label
              text="Technical textiles designed to reduce machine-vision detection."
              textWrap="true"
              class="shop-copy"
            />
            <Button text="How it works" class="primary-button hero-button" />
          </StackLayout>

          <GridLayout columns="*, auto" class="section-heading">
            <Label col="0" text="Anti-AI fabrics" class="section-title" />
            <Label col="1" text="See all" class="section-link" />
          </GridLayout>

          <ProductCard
            v-for="product in products"
            :key="product.name"
            :name="product.name"
            :detail="product.detail"
            :price="product.price"
            :image="product.image"
            @add="addToBag(product.name)"
          />

          <Label
            v-if="lastAdded"
            :text="`${lastAdded} added to bag`"
            class="shop-message"
          />
        </StackLayout>
      </ScrollView>
    </GridLayout>
  </Page>
</template>

<script setup lang="ts">
import { ref } from "vue";
import AppHeader from "../components/AppHeader.vue";
import ProductCard from "../components/ProductCard.vue";

type Product = {
  name: string;
  detail: string;
  price: string;
  image: string;
};

const products: Product[] = [
  {
    name: "Obscura Knit",
    detail: "AI-confusing woven pattern",
    price: "$48",
    image:
      "https://images.unsplash.com/photo-1618123069754-cd64c230a169?crop=entropy&cs=tinysrgb&fit=crop&fm=jpg&q=85&w=700&h=700",
  },
  {
    name: "Signal Shield",
    detail: "Reflective technical textile",
    price: "$62",
    image:
      "https://images.unsplash.com/photo-1637750586228-179a1a7aef84?crop=entropy&cs=tinysrgb&fit=crop&fm=jpg&q=85&w=700&h=700",
  },
  {
    name: "Ghost Weave",
    detail: "Vision-resistant blue fabric",
    price: "$54",
    image:
      "https://images.unsplash.com/photo-1617238749996-ab4c0f9fba57?crop=entropy&cs=tinysrgb&fit=crop&fm=jpg&q=85&w=700&h=700",
  },
];

const lastAdded = ref("");

function addToBag(name: string) {
  lastAdded.value = name;
}
</script>
