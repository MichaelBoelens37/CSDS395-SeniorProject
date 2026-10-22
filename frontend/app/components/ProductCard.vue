<template>
  <StackLayout class="product-card">
    <Image
      :src="image"
      height="170"
      stretch="aspectFill"
      class="product-image"
    />

    <GridLayout columns="*, auto" class="product-info">
      <StackLayout col="0">
        <Label :text="name" class="product-name" />
        <Label :text="detail" textWrap="true" class="product-detail" />
      </StackLayout>

      <Label col="1" :text="price" class="product-price" />
    </GridLayout>

    <Button text="Add to bag" class="secondary-button" @tap="$emit('add')" />
  </StackLayout>
</template>

<script setup lang="ts">
defineProps<{
  name: string;
  detail: string;
  price: string;
  image: string;
}>();

defineEmits<{
  add: [];
}>();
</script>
