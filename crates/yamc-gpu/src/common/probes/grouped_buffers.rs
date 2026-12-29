//! Buffers grouped in a struct bind as they would one by one, and a helper can
//! take the struct, or one of its buffers, whether it reads or writes it.

use cubecl::prelude::*;

use crate::common::launch::Buffer;

#[derive(CubeLaunch, CubeType)]
struct Table {
    offsets: Box<[u32]>,
    values: Box<[f64]>,
}

#[derive(CubeLaunch, CubeType)]
struct Sums {
    rows: Box<[f64]>,
    total: Box<[Atomic<u64>]>,
}

#[cube]
fn sum_between(values: &[f64], start: u32, end: u32) -> f64 {
    let mut sum = 0.0_f64;
    let mut i = start;
    while i < end {
        sum += values[i as usize];
        i += 1u32;
    }
    sum
}

#[cube]
fn row_sum(table: &Table, row: u32) -> f64 {
    sum_between(
        &table.values,
        table.offsets[row as usize],
        table.offsets[(row + 1u32) as usize],
    )
}

#[cube]
fn record(sums: &mut Sums, row: usize, sum: f64) {
    sums.rows[row] = sum;
    sums.total[0].fetch_add(sum as u64);
}

#[cube(launch)]
fn sum_rows(first: Table, scale: &[f64], second: Table, mut sums: Sums) {
    let row = ABSOLUTE_POS as u32;
    let sum = scale[0] * row_sum(&first, row) + row_sum(&second, row);
    record(&mut sums, ABSOLUTE_POS, sum);
}

#[test]
fn grouped_buffers_bind_in_order() {
    let Ok(ctx) = crate::GpuContext::new() else {
        println!("no Vulkan f64 adapter -- skipping");
        return;
    };
    let client = ctx.client();
    let offsets = Buffer::of(&client, &[0u32, 1, 3]);
    let values = Buffer::of(&client, &[1.0_f64, 2.0, 3.0]);
    let scale = Buffer::of(&client, &[10.0_f64]);
    let more = Buffer::of(&client, &[100.0_f64, 200.0, 300.0]);
    let rows = Buffer::zeroed::<f64>(&client, 2);
    let total = Buffer::zeroed::<u64>(&client, 1);
    sum_rows::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(2),
        TableLaunch::new(offsets.arg(), values.arg()),
        scale.arg(),
        TableLaunch::new(offsets.arg(), more.arg()),
        SumsLaunch::new(rows.arg(), total.arg()),
    );
    assert_eq!(rows.read::<f64>(&client), [110.0, 550.0]);
    assert_eq!(total.read::<u64>(&client), [660]);
}
